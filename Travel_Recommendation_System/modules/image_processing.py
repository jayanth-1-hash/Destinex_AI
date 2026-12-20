"""Image validation, OpenCV preprocessing, and SSRF-safe URL image ingestion."""

from __future__ import annotations

import base64
import ipaddress
import socket
import tempfile
import uuid
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError
from werkzeug.datastructures import FileStorage

from config import Config
from modules.cloud_storage import is_blob_storage_configured, upload_image_bytes
from modules.geolocation import extract_exif_gps_from_image

_FORMAT_META = {
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
    ".png": ("PNG", "image/png"),
    ".webp": ("WEBP", "image/webp"),
}


@dataclass
class ProcessedImageResult:
    """Metadata produced after validating and normalizing an input photo."""

    saved_path: Path
    relative_url: str
    width: int
    height: int
    exif_lat: float | None
    exif_lon: float | None
    quality_note: str
    is_ephemeral_scratch: bool = False
    thumbnail_data: str = ""


def _is_public_ip(ip_str: str) -> bool:
    """Return True only if IP is globally routable (blocks SSRF private/loopback targets)."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return not (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_image_url(url: str) -> tuple[bool, str | None]:
    """Validate URL scheme and verify resolved DNS addresses are public."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False, "Only valid http or https image URLs are allowed."

    hostname = parsed.hostname
    if not hostname:
        return False, "Image URL is missing a hostname."

    if hostname.lower() in {"localhost", "127.0.0.1", "::1"}:
        return False, "Local or private network URLs are blocked for security."

    try:
        addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        return False, "Could not resolve the image URL hostname."

    ips = {entry[4][0] for entry in addr_info if entry[4]}
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        return False, "Requests to private or internal IP addresses are blocked."

    return True, None


def _finalize_image_bytes(
    raw_bytes: bytes,
    upload_folder: Path,
    extension_hint: str = ".jpg",
) -> tuple[ProcessedImageResult | None, str | None]:
    """Verify image structure via Pillow, extract EXIF GPS, and save safely."""
    if not raw_bytes:
        return None, "Uploaded file is empty."
    if len(raw_bytes) > Config.MAX_CONTENT_LENGTH:
        return None, "Image exceeds the 10 MB file size limit."

    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(BytesIO(raw_bytes)) as img:
            exif_lat, exif_lon = extract_exif_gps_from_image(img)
            normalized = ImageOps.exif_transpose(img).convert("RGB")
            width, height = normalized.size
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "File is not a valid supported image."

    if width < 32 or height < 32:
        return None, "Image dimensions are too small for landmark analysis."

    gray = normalized.convert("L")
    laplacian = gray.filter(
        ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128)
    )
    blur_score = float(ImageStat.Stat(laplacian).var[0])
    mean_brightness = float(ImageStat.Stat(gray).mean[0])

    max_dim = 1280
    if max(width, height) > max_dim:
        scale = max_dim / max(width, height)
        new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
        normalized = normalized.resize((new_w, new_h), Image.Resampling.LANCZOS)
        width, height = new_w, new_h

    safe_ext = extension_hint.lower() if extension_hint.lower() in _FORMAT_META else ".jpg"
    pil_fmt, mime_type = _FORMAT_META[safe_ext]
    filename = f"{uuid.uuid4().hex}{safe_ext}"

    buf = BytesIO()
    try:
        normalized.save(buf, format=pil_fmt, quality=90)
    except OSError:
        return None, "Failed to encode processed image."
    encoded_bytes = buf.getvalue()

    thumb_img = normalized.copy()
    thumb_img.thumbnail((560, 560), Image.Resampling.LANCZOS)
    thumb_buf = BytesIO()
    thumbnail_data = ""
    try:
        thumb_img.save(thumb_buf, format="JPEG", quality=74, optimize=True)
        b64_str = base64.b64encode(thumb_buf.getvalue()).decode("ascii")
        thumbnail_data = f"data:image/jpeg;base64,{b64_str}"
    except OSError:
        thumbnail_data = ""

    if is_blob_storage_configured():
        blob_url, blob_err = upload_image_bytes(filename, encoded_bytes, content_type=mime_type)
        if not blob_url:
            return None, blob_err or "Cloud image upload failed. Please try again."
        scratch_dir = Path(tempfile.gettempdir()) / "destinex_scratch"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        dest_path = scratch_dir / filename
        try:
            dest_path.write_bytes(encoded_bytes)
        except OSError:
            return None, "Failed to stage temporary image for AI analysis."
        relative_url = blob_url
        is_ephemeral = True
    else:
        upload_folder.mkdir(parents=True, exist_ok=True)
        dest_path = upload_folder / filename
        try:
            dest_path.write_bytes(encoded_bytes)
        except OSError:
            return None, "Failed to write processed image to disk."
        relative_url = f"/static/uploads/{filename}"
        is_ephemeral = False

    notes = []
    if blur_score < 25.0:
        notes.append("slightly soft focus")
    if mean_brightness < 45.0:
        notes.append("low-light photo")
    quality_note = ", ".join(notes) if notes else "good visual clarity"

    return (
        ProcessedImageResult(
            saved_path=dest_path,
            relative_url=relative_url,
            width=width,
            height=height,
            exif_lat=exif_lat,
            exif_lon=exif_lon,
            quality_note=quality_note,
            is_ephemeral_scratch=is_ephemeral,
            thumbnail_data=thumbnail_data,
        ),
        None,
    )


def validate_and_save_upload(
    file_storage: FileStorage | None,
    upload_folder: Path | None = None,
) -> tuple[ProcessedImageResult | None, str | None]:
    """Validate an uploaded FileStorage object and save a normalized copy."""
    if not file_storage or not file_storage.filename:
        return None, "Please select an image file to upload."

    ext = Path(file_storage.filename).suffix.lower().lstrip(".")
    if ext not in Config.ALLOWED_EXTENSIONS:
        return None, f"Unsupported format '.{ext}'. Allowed: JPG, PNG, WEBP."

    raw_bytes = file_storage.read(Config.MAX_CONTENT_LENGTH + 1)
    if len(raw_bytes) > Config.MAX_CONTENT_LENGTH:
        return None, "Image exceeds the 10 MB file size limit."

    return _finalize_image_bytes(raw_bytes, upload_folder or Config.UPLOAD_FOLDER, f".{ext}")


def validate_and_fetch_image_url(
    image_url: str,
    upload_folder: Path | None = None,
) -> tuple[ProcessedImageResult | None, str | None]:
    """Safely download a public image URL (blocking SSRF) and preprocess it."""
    ok, err = validate_public_image_url(image_url)
    if not ok:
        return None, err

    try:
        resp = requests.get(
            image_url.strip(),
            timeout=8,
            stream=True,
            allow_redirects=False,
            headers={"User-Agent": "TravelCompanionBot/1.0"},
        )
    except requests.RequestException:
        return None, "Unable to fetch the image from the provided URL."

    if 300 <= resp.status_code < 400:
        return None, "Redirecting image URLs are not permitted for security reasons."
    if resp.status_code != 200:
        return None, f"Image URL returned HTTP {resp.status_code}."

    content_type = resp.headers.get("Content-Type", "").lower()
    if content_type and not content_type.startswith("image/"):
        return None, "Provided URL does not point to an image resource."

    chunks = []
    total = 0
    for chunk in resp.iter_content(chunk_size=65536):
        if chunk:
            total += len(chunk)
            if total > Config.MAX_CONTENT_LENGTH:
                return None, "Remote image exceeds the 10 MB limit."
            chunks.append(chunk)

    ext = Path(urlparse(image_url).path).suffix or ".jpg"
    return _finalize_image_bytes(b"".join(chunks), upload_folder or Config.UPLOAD_FOLDER, ext)
