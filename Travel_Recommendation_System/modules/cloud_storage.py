"""Cloud object storage adapter using Vercel Blob (with clean local fallback & legacy recovery)."""

from __future__ import annotations

import logging
import mimetypes
import os
from pathlib import Path
import threading

from config import Config

logger = logging.getLogger(__name__)
_RECOVERY_LOCK = threading.Lock()
_RECOVERY_CACHE: dict[str, str | None] = {}


def is_blob_storage_configured(token: str | None = None) -> bool:
    """Return True when a Vercel Blob read-write token is available."""
    resolved = (token if token is not None else os.environ.get("BLOB_READ_WRITE_TOKEN") or Config.BLOB_READ_WRITE_TOKEN).strip()
    return bool(resolved)


def upload_image_bytes(
    filename: str,
    data: bytes,
    content_type: str = "image/jpeg",
    token: str | None = None,
) -> tuple[str | None, str | None]:
    """Upload normalized image bytes to Vercel Blob and return (public_url, error_message)."""
    resolved = (token if token is not None else os.environ.get("BLOB_READ_WRITE_TOKEN") or Config.BLOB_READ_WRITE_TOKEN).strip()
    if not resolved:
        return None, None

    if not os.environ.get("BLOB_READ_WRITE_TOKEN"):
        os.environ["BLOB_READ_WRITE_TOKEN"] = resolved

    try:
        from vercel.blob import sync as vercel_blob_sync

        result = vercel_blob_sync.put_blob(
            f"uploads/{filename}",
            data,
            access="public",
            content_type=content_type,
            add_random_suffix=True,
        )
        return str(result.url), None
    except Exception as exc:
        logger.warning("Vercel Blob upload failed for %s: %s", filename, exc)
        return None, f"Cloud image upload failed: {exc}"


def resolve_or_recover_upload_path(
    file_path: str,
    local_dirs: list[Path],
    token: str | None = None,
) -> tuple[str | None, bool]:
    """Verify upload availability and recover/migrate legacy local paths to Vercel Blob when possible.

    Returns (resolved_url_or_path, is_available).
    """
    raw = (file_path or "").strip()
    if not raw:
        return None, False
    if raw.startswith(("http://", "https://")):
        return raw, True

    safe_name = Path(raw).name
    if not safe_name:
        return None, False

    for folder in local_dirs:
        candidate = folder / safe_name
        if candidate.is_file():
            if is_blob_storage_configured(token):
                ctype = mimetypes.guess_type(safe_name)[0] or "image/jpeg"
                try:
                    blob_url, _ = upload_image_bytes(safe_name, candidate.read_bytes(), content_type=ctype, token=token)
                    if blob_url:
                        return blob_url, True
                except OSError:
                    pass
            return raw, True

    if is_blob_storage_configured(token):
        with _RECOVERY_LOCK:
            if safe_name in _RECOVERY_CACHE:
                cached = _RECOVERY_CACHE[safe_name]
                return cached, bool(cached)
        resolved = (token if token is not None else os.environ.get("BLOB_READ_WRITE_TOKEN") or Config.BLOB_READ_WRITE_TOKEN).strip()
        if resolved and not os.environ.get("BLOB_READ_WRITE_TOKEN"):
            os.environ["BLOB_READ_WRITE_TOKEN"] = resolved
        try:
            from vercel.blob import sync as vercel_blob_sync

            stem = Path(safe_name).stem
            listing = vercel_blob_sync.query_blobs(prefix=f"uploads/{stem}", limit=2)
            blobs = getattr(listing, "blobs", None) or []
            if blobs:
                recovered_url = str(blobs[0].url)
                with _RECOVERY_LOCK:
                    _RECOVERY_CACHE[safe_name] = recovered_url
                return recovered_url, True
        except Exception as exc:
            logger.debug("Blob legacy lookup skipped for %s: %s", safe_name, exc)
        with _RECOVERY_LOCK:
            _RECOVERY_CACHE[safe_name] = None

    return None, False
