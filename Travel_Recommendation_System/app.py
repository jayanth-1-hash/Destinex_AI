"""Main Flask application factory and routes for the AI Travel Companion."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import unquote

from flask import (
    Flask,
    Response,
    abort,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
import requests
from sqlalchemy import func, select

from config import BASE_DIR, Config
from database.db_connection import SessionFactory, build_engine, get_db_session, init_db
from database.models import (
    AnalysisMetadata,
    Destination,
    ImageAnalysis,
    LocalAmenity,
    NearbySpot,
    Recommendation,
    TransitRoute,
    UploadedImage,
    User,
    UserActivity,
    UserLoginLog,
    UserProfile,
    UserSavedDestination,
    UserSearchLog,
)
from database.seed_data import seed_database
from modules.ai_recognition import _verify_place_online, identify_destination
from modules.cloud_storage import is_blob_storage_configured, resolve_or_recover_upload_path
from modules.geolocation import validate_coordinates
from modules.session_store import DatabaseSessionInterface, PersistentChatbotSessionStore
from modules.authentication import (
    admin_session_guard,
    authenticate_admin,
    authenticate_user,
    clear_admin_failures,
    clear_admin_session,
    ensure_env_admin,
    get_admin_csrf_token,
    is_admin_rate_limited,
    login_required,
    mask_email,
    record_admin_failure,
    register_user,
    update_user_preferences,
    validate_admin_csrf,
)
from modules.destination_photo_manifest import DESTINATION_PHOTO_URLS
from modules.image_processing import validate_and_fetch_image_url, validate_and_save_upload
from modules.place_enrichment import enrich_location_bundle, fetch_enriched_transportation
from modules.recommendation import compute_recommendations, get_destination_details
from modules.social_graph import (
    cancel_friend_request,
    get_destination_reviews_summary,
    get_friend_profile_view,
    get_friends_overview,
    remove_friend_connection,
    respond_friend_request,
    send_friend_request,
    submit_review,
)
from modules.sarvam_chatbot import (
    RATE_LIMITER as CHATBOT_RATE_LIMITER,
    SESSION_STORE as CHATBOT_SESSION_STORE,
    SUPPORTED_LANGUAGES as CHATBOT_LANGUAGES,
    TTS_RATE_LIMITER as CHATBOT_TTS_RATE_LIMITER,
    get_chatbot_csrf_token,
    get_or_create_chatbot_sid,
    get_public_route_registry,
    process_chatbot_turn,
    synthesize_speech_with_sarvam,
    transcribe_audio_with_sarvam,
    validate_chatbot_csrf,
)


def _parse_optional_float(raw: str | None) -> float | None:
    if not raw or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError:
        return None


def _extract_request_geo(fallback_city: str = "") -> dict[str, Any]:
    """Extract client IP and best-available geographical context (Vercel headers, browser GPS, or home city)."""
    fwd_for = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
    ip_addr = fwd_for or (request.remote_addr or "127.0.0.1")

    city = unquote((request.headers.get("X-Vercel-IP-City") or "").strip())
    region = unquote((request.headers.get("X-Vercel-IP-Country-Region") or "").strip())
    country = unquote((request.headers.get("X-Vercel-IP-Country") or "").strip())
    lat = _parse_optional_float(request.headers.get("X-Vercel-IP-Latitude"))
    lon = _parse_optional_float(request.headers.get("X-Vercel-IP-Longitude"))

    b_lat = _parse_optional_float(request.form.get("browser_lat") if request.form else None)
    b_lon = _parse_optional_float(request.form.get("browser_lon") if request.form else None)
    source = "local"
    if b_lat is not None and b_lon is not None:
        lat, lon = b_lat, b_lon
        source = "browser-gps"
    elif city or country:
        source = "vercel-geo"
    elif (fallback_city or "").strip():
        city = fallback_city.strip()
        source = "profile-city"

    return {
        "ip_address": ip_addr[:64],
        "city": city[:120],
        "region": region[:120],
        "country": country[:100],
        "latitude": lat,
        "longitude": lon,
        "location_source": source,
        "user_agent": (request.headers.get("User-Agent") or "")[:255],
    }


def _record_login_event(
    db,
    *,
    user_id: int | None,
    identifier: str,
    status: str,
    fallback_city: str = "",
) -> None:
    geo = _extract_request_geo(fallback_city=fallback_city)
    db.add(
        UserLoginLog(
            user_id=user_id,
            identifier=(identifier or "")[:160],
            status=status[:32],
            ip_address=geo["ip_address"],
            city=geo["city"],
            region=geo["region"],
            country=geo["country"],
            latitude=geo["latitude"],
            longitude=geo["longitude"],
            location_source=geo["location_source"],
            user_agent=geo["user_agent"],
        )
    )
    db.flush()


def _record_search_event(
    db,
    *,
    user_id: int | None,
    search_type: str,
    query_text: str,
    region_filter: str = "",
    location_label: str = "",
    lat: float | None = None,
    lon: float | None = None,
) -> None:
    clean_query = (query_text or "").strip()
    if not clean_query:
        return
    db.add(
        UserSearchLog(
            user_id=user_id,
            search_type=(search_type or "directory")[:48],
            query_text=clean_query[:300],
            region_filter=(region_filter or "")[:64],
            location_label=(location_label or "")[:160],
            latitude=lat,
            longitude=lon,
        )
    )
    db.flush()


_META_LOCK = threading.Lock()
_META_CACHE: dict[int, dict[str, Any]] = {}


def _meta_file_path(upload_folder: Path, analysis_id: int) -> Path:
    return upload_folder / f".analysis_meta_{analysis_id}.json"


def _persist_analysis_metadata_dict(
    upload_folder: Path,
    analysis_id: int,
    payload: dict[str, Any],
    session_factory: Any = None,
) -> None:
    """Persist structured recognition metadata dict to DB, L1 cache, and fallback JSON."""
    serialized = json.dumps(payload, ensure_ascii=False)
    with _META_LOCK:
        _META_CACHE[analysis_id] = payload
    if session_factory is not None:
        try:
            with get_db_session(session_factory) as db:
                row = db.get(AnalysisMetadata, analysis_id)
                if row is None:
                    db.add(AnalysisMetadata(analysis_id=analysis_id, payload_json=serialized))
                else:
                    row.payload_json = serialized
        except Exception:
            pass
    try:
        _meta_file_path(upload_folder, analysis_id).write_text(serialized, encoding="utf-8")
    except OSError:
        pass


def _save_analysis_metadata(
    upload_folder: Path,
    analysis_id: int,
    rec_result: Any,
    session_factory: Any = None,
) -> None:
    """Persist structured recognition & dynamic lookup metadata in DB and local L1 cache."""
    payload = {
        "recognition_status": getattr(rec_result, "recognition_status", "UNIDENTIFIED"),
        "landmark_name": getattr(rec_result, "landmark_name", None),
        "city": getattr(rec_result, "city", None),
        "district": getattr(rec_result, "district", None),
        "state": getattr(rec_result, "state", None),
        "country": getattr(rec_result, "country", None),
        "latitude": getattr(rec_result, "latitude", None),
        "longitude": getattr(rec_result, "longitude", None),
        "visual_confidence": getattr(rec_result, "visual_confidence", 0.0),
        "db_match_confidence": getattr(rec_result, "db_match_confidence", None),
        "verification_status": getattr(rec_result, "verification_status", "UNVERIFIED"),
        "coordinate_precision": getattr(rec_result, "coordinate_precision", "none"),
        "enrichment_status": dict(getattr(rec_result, "enrichment_status", {}) or {}),
        "info_source": getattr(rec_result, "info_source", ""),
        "description": getattr(rec_result, "description", ""),
        "official_url": getattr(rec_result, "official_url", ""),
        "place_image_url": getattr(rec_result, "place_image_url", ""),
        "plausible_destination_ids": list(getattr(rec_result, "plausible_destination_ids", []) or []),
        "dynamic_nearby_spots": list(getattr(rec_result, "dynamic_nearby_spots", []) or []),
        "dynamic_hotels": list(getattr(rec_result, "dynamic_hotels", []) or []),
        "dynamic_transit": list(getattr(rec_result, "dynamic_transit", []) or []),
        "dynamic_transport": dict(getattr(rec_result, "dynamic_transport", {}) or {}),
    }
    _persist_analysis_metadata_dict(upload_folder, analysis_id, payload, session_factory=session_factory)


def _load_analysis_metadata(
    upload_folder: Path,
    analysis_id: int,
    session_factory: Any = None,
) -> dict[str, Any] | None:
    with _META_LOCK:
        if analysis_id in _META_CACHE:
            return _META_CACHE[analysis_id]
    if session_factory is not None:
        try:
            with get_db_session(session_factory) as db:
                row = db.get(AnalysisMetadata, analysis_id)
                if row and row.payload_json:
                    data = json.loads(row.payload_json)
                    if isinstance(data, dict):
                        with _META_LOCK:
                            _META_CACHE[analysis_id] = data
                        return data
        except Exception:
            pass
    meta_path = _meta_file_path(upload_folder, analysis_id)
    if meta_path.exists():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                with _META_LOCK:
                    _META_CACHE[analysis_id] = data
                return data
        except (OSError, json.JSONDecodeError):
            return None
    return None


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    upload_folder = Path(app.config["UPLOAD_FOLDER"])
    upload_folder.mkdir(parents=True, exist_ok=True)
    default_static_uploads = Path(__file__).resolve().parent / "static" / "uploads"
    if upload_folder.resolve() != default_static_uploads.resolve():
        @app.route("/static/uploads/<path:filename>")
        def uploaded_tmp_file(filename: str):
            return send_from_directory(upload_folder, filename)

    dest_images_folder = Path(app.config.get("DESTINATION_IMAGES_FOLDER", Config.DESTINATION_IMAGES_FOLDER))
    tmp_dest_cache_dir = upload_folder.parent / "destination_photos"
    tmp_dest_cache_dir.mkdir(parents=True, exist_ok=True)

    @app.route("/static/images/destinations/<path:filename>")
    def destination_photo_asset(filename: str):
        safe_name = Path(filename).name
        if not safe_name or safe_name != filename or ".." in filename:
            abort(404)
        local_file = dest_images_folder / safe_name
        if local_file.is_file():
            return send_from_directory(dest_images_folder, safe_name, max_age=86400)

        stem = Path(safe_name).stem
        cached_file = tmp_dest_cache_dir / f"{stem}.jpg"
        if cached_file.is_file():
            return send_from_directory(tmp_dest_cache_dir, f"{stem}.jpg", max_age=86400)

        remote_url = DESTINATION_PHOTO_URLS.get(stem)
        if not remote_url:
            abort(404)

        try:
            resp = requests.get(
                remote_url,
                headers={"User-Agent": "DestinexAI/1.0 (https://github.com/jayanth-1-hash/Destinex_AI)"},
                timeout=8,
            )
            ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
            if resp.status_code == 200 and len(resp.content) > 1000 and ctype.startswith("image/"):
                try:
                    cached_file.write_bytes(resp.content)
                except OSError:
                    pass
                return Response(
                    resp.content,
                    mimetype=ctype or "image/jpeg",
                    headers={"Cache-Control": "public, max-age=86400, s-maxage=86400"},
                )
        except requests.RequestException:
            pass
        return redirect(remote_url, code=302)

    def _render_brand_icon_bytes(size: int = 64, as_ico: bool = False) -> bytes:
        from io import BytesIO
        from PIL import Image, ImageDraw

        s = max(16, min(512, int(size)))
        img = Image.new("RGBA", (s, s), (16, 42, 67, 255))
        draw = ImageDraw.Draw(img)
        pad = max(2, s // 8)
        draw.ellipse([pad, pad, s - pad, s - pad], fill=(15, 118, 110, 255))
        cx, cy = s // 2, s // 2
        r_dot = max(2, s // 7)
        draw.polygon(
            [(cx, pad + 2), (s - pad - 2, cy), (cx, s - pad - 2), (pad + 2, cy)],
            outline=(245, 158, 11, 255),
        )
        draw.ellipse([cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot], fill=(245, 158, 11, 255))
        buf = BytesIO()
        if as_ico:
            img.save(buf, format="ICO", sizes=[(32, 32), (16, 16)])
        else:
            img.save(buf, format="PNG")
        return buf.getvalue()

    @app.route("/static/brand/<path:filename>")
    def static_brand_fallback(filename: str):
        safe_name = Path(filename).name
        brand_dir = BASE_DIR / "static" / "brand"
        target = brand_dir / safe_name
        if target.is_file():
            ctype = "image/svg+xml" if safe_name.endswith(".svg") else "image/png"
            return send_from_directory(brand_dir, safe_name, mimetype=ctype, max_age=86400)
        size_map = {
            "destinex-mark-16.png": 16,
            "destinex-mark-32.png": 32,
            "apple-touch-icon.png": 180,
            "icon-192.png": 192,
            "icon-512.png": 512,
            "destinex-logo-dark.png": 128,
            "destinex-logo-light.png": 128,
        }
        if safe_name in size_map:
            return Response(
                _render_brand_icon_bytes(size_map[safe_name]),
                mimetype="image/png",
                headers={"Cache-Control": "public, max-age=86400, s-maxage=86400"},
            )
        abort(404)

    @app.route("/static/favicon.ico")
    def static_favicon_fallback():
        ico_path = BASE_DIR / "static" / "favicon.ico"
        if ico_path.is_file():
            return send_from_directory(BASE_DIR / "static", "favicon.ico", max_age=86400)
        png_path = BASE_DIR / "static" / "brand" / "destinex-mark-32.png"
        if png_path.is_file():
            return send_from_directory(
                BASE_DIR / "static" / "brand", "destinex-mark-32.png", mimetype="image/png", max_age=86400
            )
        return Response(
            _render_brand_icon_bytes(32, as_ico=True),
            mimetype="image/x-icon",
            headers={"Cache-Control": "public, max-age=86400, s-maxage=86400"},
        )

    db_url = app.config.get("DATABASE_URL", Config.DATABASE_URL)
    if db_url != Config.DATABASE_URL:
        from sqlalchemy.orm import scoped_session, sessionmaker

        custom_engine = build_engine(db_url)
        init_db(custom_engine)
        app_session_factory = scoped_session(
            sessionmaker(bind=custom_engine, autoflush=False, expire_on_commit=False)
        )
    else:
        init_db()
        app_session_factory = SessionFactory

    app.session_interface = DatabaseSessionInterface(app_session_factory)
    chatbot_store = PersistentChatbotSessionStore(app_session_factory, CHATBOT_SESSION_STORE)

    with get_db_session(app_session_factory) as db:
        seed_database(db)
        ensure_env_admin(
            db,
            username=app.config.get("ADMIN_USERNAME", ""),
            email=app.config.get("ADMIN_EMAIL", ""),
            password=app.config.get("ADMIN_PASSWORD", ""),
            password_hash=app.config.get("ADMIN_PASSWORD_HASH", ""),
        )

    @app.before_request
    def load_logged_in_user() -> None:
        user_id = session.get("user_id")
        g.current_user = None
        if user_id:
            with get_db_session(app_session_factory) as db:
                user = db.get(User, user_id)
                if user:
                    _ = user.profile
                    db.expunge_all()
                    g.current_user = user
                else:
                    session.clear()

    @app.teardown_appcontext
    def remove_session(_exc=None) -> None:
        app_session_factory.remove()

    @app.route("/")
    def index():
        with get_db_session(app_session_factory) as db:
            featured = list(
                db.scalars(
                    select(Destination)
                    .order_by(Destination.is_top_500.desc(), Destination.avg_rating.desc(), Destination.id)
                ).all()
            )
            for item in featured:
                db.expunge(item)
        return render_template("index.html", featured=featured, total_places=len(featured))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if session.get("user_id"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            full_name = request.form.get("full_name", "")
            home_city = request.form.get("home_city", "")
            interests = request.form.getlist("interests")
            cats = ",".join(interests) if interests else "temple,nature,heritage"

            with get_db_session(app_session_factory) as db:
                user, err = register_user(
                    db,
                    username=username,
                    email=email,
                    password=password,
                    full_name=full_name,
                    preferred_categories=cats,
                    home_city=home_city,
                )
                if err:
                    flash(err, "error")
                    return render_template("register.html"), 400
                _record_login_event(
                    db,
                    user_id=user.id,
                    identifier=user.username,
                    status="register",
                    fallback_city=home_city,
                )
                session["user_id"] = user.id
                flash(f"Welcome, {user.username}! Start by uploading a travel photo.", "success")
                next_url = request.args.get("next") or request.form.get("next")
                return redirect(next_url or url_for("dashboard"))

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            if session.get("admin_user_id"):
                with get_db_session(app_session_factory) as db:
                    adm, _ = admin_session_guard(db)
                    if adm:
                        db.expunge_all()
                        return redirect(url_for("admin_dashboard"))
            if session.get("user_id"):
                return redirect(url_for("dashboard"))

        if request.method == "POST":
            identifier = request.form.get("identifier", "").strip()
            password = request.form.get("password", "")
            client_key = f"{request.remote_addr or 'local'}:{identifier.lower()}"

            wait_secs = is_admin_rate_limited(client_key)
            if wait_secs > 0:
                flash(f"Too many failed sign-in attempts. Please wait {wait_secs}s and try again.", "error")
                return render_template("login.html"), 429

            with get_db_session(app_session_factory) as db:
                user = authenticate_user(db, identifier, password)
                if not user:
                    record_admin_failure(client_key)
                    _record_login_event(
                        db,
                        user_id=None,
                        identifier=identifier,
                        status="failed",
                    )
                    flash("Invalid username/email or password.", "error")
                    return render_template("login.html"), 401

                if user.role not in {"admin", "user"}:
                    session.clear()
                    flash("Account role is unsupported or unauthorized.", "error")
                    return render_template("login.html"), 403

                clear_admin_failures(client_key)
                user_home_city = user.profile.home_city if user.profile else ""
                _record_login_event(
                    db,
                    user_id=user.id,
                    identifier=user.username,
                    status="success",
                    fallback_city=user_home_city,
                )
                session["user_id"] = user.id

                if user.role == "admin":
                    timeout_mins = max(5, int(app.config.get("ADMIN_SESSION_TIMEOUT_MINUTES", 30)))
                    session["admin_user_id"] = user.id
                    session["admin_expires_at"] = time.time() + (timeout_mins * 60)
                    flash(f"Signed in as administrator {user.username}.", "success")
                    return redirect(url_for("admin_dashboard"))

                clear_admin_session()
                flash(f"Signed in as {user.username}.", "success")
                next_url = (request.args.get("next") or request.form.get("next") or "").strip()
                # Reject open redirects or admin paths for standard users
                if not next_url.startswith("/") or next_url.startswith("//") or next_url.startswith("/admin"):
                    next_url = ""
                return redirect(next_url or url_for("dashboard"))

        return render_template("login.html")

    @app.route("/logout", methods=["POST", "GET"])
    def logout():
        session.clear()
        flash("You have been signed out.", "info")
        return redirect(url_for("index"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        user_id = session["user_id"]
        with get_db_session(app_session_factory) as db:
            recent_uploads = list(
                db.scalars(
                    select(UploadedImage)
                    .where(UploadedImage.user_id == user_id)
                    .order_by(UploadedImage.uploaded_at.desc())
                    .limit(4)
                ).all()
            )
            recent_items = []
            local_upload_dirs = [upload_folder, default_static_uploads]
            for up in recent_uploads:
                resolved_url, available = resolve_or_recover_upload_path(up.file_path, local_upload_dirs)
                if resolved_url and resolved_url != up.file_path:
                    up.file_path = resolved_url
                    db.flush()
                analysis = db.scalar(
                    select(ImageAnalysis).where(ImageAnalysis.uploaded_image_id == up.id)
                )
                dest = None
                if analysis:
                    target_id = analysis.confirmed_destination_id or analysis.predicted_destination_id
                    if target_id:
                        dest = db.get(Destination, target_id)
                display_url = up.file_path
                if not available and up.thumbnail_data:
                    display_url = url_for("serve_upload_photo", upload_id=up.id)
                    available = True
                recent_items.append(
                    {
                        "upload": up,
                        "display_url": display_url,
                        "analysis": analysis,
                        "destination": dest,
                        "photo_unavailable": not available,
                    }
                )

            popular_hubs = list(
                db.scalars(
                    select(Destination)
                    .order_by(Destination.is_top_500.desc(), Destination.avg_rating.desc(), Destination.id)
                ).all()
            )
            social_overview = get_friends_overview(db, user_id)

            # Detach before template rendering
            db.expunge_all()

        return render_template(
            "dashboard.html",
            recent_items=recent_items,
            popular_hubs=popular_hubs,
            friend_activities=social_overview["friend_activities"],
        )

    @app.route("/upload", methods=["GET", "POST"])
    @login_required
    def upload():
        user_id = session["user_id"]
        if request.method == "GET":
            with get_db_session(app_session_factory) as db:
                hubs = list(
                    db.scalars(
                        select(Destination)
                        .where(Destination.is_top_500.is_(True))
                        .order_by(Destination.name)
                    ).all()
                )
                db.expunge_all()
            return render_template("upload.html", hubs=hubs)

        image_url = request.form.get("image_url", "").strip()
        scene_hint = request.form.get("scene_hint", "").strip()
        browser_lat = _parse_optional_float(request.form.get("browser_lat"))
        browser_lon = _parse_optional_float(request.form.get("browser_lon"))
        photo_file = request.files.get("photo")

        if photo_file and photo_file.filename:
            processed, err = validate_and_save_upload(photo_file, upload_folder)
            source_url = None
        elif image_url:
            processed, err = validate_and_fetch_image_url(image_url, upload_folder)
            source_url = image_url
        else:
            flash("Please upload a photo or provide a valid public image URL.", "error")
            return redirect(url_for("upload"))

        if err or processed is None:
            flash(err or "Could not process image.", "error")
            return redirect(url_for("upload"))

        with get_db_session(app_session_factory) as db:
            up_row = UploadedImage(
                user_id=user_id,
                file_path=processed.relative_url,
                source_url=source_url,
                exif_lat=processed.exif_lat,
                exif_lon=processed.exif_lon,
                width=processed.width,
                height=processed.height,
                thumbnail_data=processed.thumbnail_data or None,
            )
            db.add(up_row)
            db.flush()

            try:
                rec_result = identify_destination(
                    db,
                    image_path=processed.saved_path,
                    exif_lat=processed.exif_lat,
                    exif_lon=processed.exif_lon,
                    browser_lat=browser_lat,
                    browser_lon=browser_lon,
                    scene_hint=scene_hint,
                )
            finally:
                if getattr(processed, "is_ephemeral_scratch", False):
                    try:
                        processed.saved_path.unlink(missing_ok=True)
                    except OSError:
                        pass

            best_dest = rec_result.best_destination
            analysis = ImageAnalysis(
                uploaded_image_id=up_row.id,
                predicted_destination_id=best_dest.id if best_dest else None,
                confidence_score=rec_result.confidence_score,
                model_used=rec_result.model_used,
                needs_clarification=rec_result.needs_clarification,
                analysis_notes=f"{rec_result.notes} ({processed.quality_note}).",
            )
            db.add(analysis)
            db.flush()

            if best_dest:
                visual_map = {c.destination.id: c.visual_score for c in rec_result.candidates}
                compute_recommendations(
                    db,
                    user_id=user_id,
                    anchor_destination=best_dest,
                    uploaded_image_id=up_row.id,
                    user_lat=processed.exif_lat or browser_lat,
                    user_lon=processed.exif_lon or browser_lon,
                    visual_scores=visual_map,
                )
                db.add(
                    UserActivity(
                        user_id=user_id,
                        activity_type="upload",
                        destination_id=best_dest.id,
                        details=f"Analyzed photo ({round(rec_result.confidence_score * 100)}% match)",
                    )
                )
                db.flush()

            _record_search_event(
                db,
                user_id=user_id,
                search_type="upload_photo",
                query_text=scene_hint or rec_result.landmark_name or (best_dest.name if best_dest else "Photo analysis"),
                region_filter=best_dest.region if best_dest else (rec_result.country or ""),
                location_label=rec_result.landmark_name or (best_dest.name if best_dest else ""),
                lat=processed.exif_lat or browser_lat or rec_result.latitude,
                lon=processed.exif_lon or browser_lon or rec_result.longitude,
            )

            analysis_id = analysis.id

        _save_analysis_metadata(upload_folder, analysis_id, rec_result, session_factory=app_session_factory)
        return redirect(url_for("recommendations", analysis_id=analysis_id))

    @app.route("/uploads/<int:upload_id>/photo")
    @login_required
    def serve_upload_photo(upload_id: int):
        """Serve database-backed compressed photo fallback for owner or active admin."""
        user_id = session["user_id"]
        with get_db_session(app_session_factory) as db:
            up_row = db.get(UploadedImage, upload_id)
            if not up_row:
                abort(404)
            is_owner = up_row.user_id == user_id
            adm_user = None
            if not is_owner and session.get("admin_user_id"):
                adm_user, _ = admin_session_guard(db)
            if not is_owner and not adm_user:
                abort(403)
            thumb = (up_row.thumbnail_data or "").strip()
            file_path = (up_row.file_path or "").strip()

        if thumb.startswith("data:image/jpeg;base64,"):
            raw = base64.b64decode(thumb.split(",", 1)[1])
            return Response(raw, mimetype="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
        if file_path.startswith(("http://", "https://")):
            return redirect(file_path, code=302)
        abort(404)

    @app.route("/recommendations/<int:analysis_id>")
    @login_required
    def recommendations(analysis_id: int):
        user_id = session["user_id"]
        with get_db_session(app_session_factory) as db:
            analysis = db.get(ImageAnalysis, analysis_id)
            if not analysis:
                flash("Analysis record not found.", "error")
                return redirect(url_for("dashboard"))

            upload_row = db.get(UploadedImage, analysis.uploaded_image_id)
            if not upload_row or upload_row.user_id != user_id:
                flash("You do not have permission to view this upload.", "error")
                return redirect(url_for("dashboard"))

            resolved_url, upload_available = resolve_or_recover_upload_path(
                upload_row.file_path, [upload_folder, default_static_uploads]
            )
            if resolved_url and resolved_url != upload_row.file_path:
                upload_row.file_path = resolved_url
                db.flush()
            upload_display_url = upload_row.file_path
            if not upload_available and upload_row.thumbnail_data:
                upload_display_url = url_for("serve_upload_photo", upload_id=upload_row.id)
                upload_available = True
            upload_photo_unavailable = not upload_available

            active_dest_id = analysis.confirmed_destination_id or analysis.predicted_destination_id
            active_dest = db.get(Destination, active_dest_id) if active_dest_id else None

            rec_rows = list(
                db.scalars(
                    select(Recommendation)
                    .where(
                        Recommendation.uploaded_image_id == upload_row.id,
                        Recommendation.user_id == user_id,
                    )
                    .order_by(Recommendation.final_score.desc())
                ).all()
            )
            enriched_recs = []
            seen_ids = set()
            for r in rec_rows:
                if r.destination_id in seen_ids:
                    continue
                dest = db.get(Destination, r.destination_id)
                if dest:
                    seen_ids.add(dest.id)
                    enriched_recs.append({"rec": r, "destination": dest})

            all_hubs = list(
                db.scalars(
                    select(Destination)
                    .where(Destination.is_top_500.is_(True))
                    .order_by(Destination.name)
                ).all()
            )
            map_points = [
                {
                    "id": item["destination"].id,
                    "name": item["destination"].name,
                    "lat": item["destination"].latitude,
                    "lon": item["destination"].longitude,
                    "category": item["destination"].category,
                    "score": round(item["rec"].final_score * 100),
                    "url": url_for("destination_detail", dest_id=item["destination"].id),
                }
                for item in enriched_recs
            ]

            dest_bundle = get_destination_details(db, active_dest.id) if active_dest else {}
            for sp in dest_bundle.get("nearby_spots", [])[:6]:
                sp_coords = validate_coordinates(sp.latitude, sp.longitude)
                if sp_coords:
                    map_points.append(
                        {
                            "id": f"spot-{sp.id}",
                            "name": sp.name,
                            "lat": sp_coords[0],
                            "lon": sp_coords[1],
                            "category": sp.category,
                            "distance_km": sp.distance_km,
                        }
                    )
            for idx, h in enumerate((dest_bundle.get("hotels") or [])[:4], start=1):
                hc = validate_coordinates(h.latitude, h.longitude)
                if hc:
                    map_points.append(
                        {
                            "id": f"hotel-{idx}",
                            "name": h.name,
                            "lat": hc[0],
                            "lon": hc[1],
                            "category": "Stay",
                        }
                    )

            db.expunge_all()

        dynamic_place = _load_analysis_metadata(upload_folder, analysis_id, session_factory=app_session_factory)
        confirm_hubs = all_hubs
        show_confirm_dropdown = bool(analysis.needs_clarification)
        if dynamic_place and not active_dest:
            rec_status = dynamic_place.get("recognition_status")
            if rec_status == "INTERNATIONAL_LOCATION":
                show_confirm_dropdown = False
            plausible_ids = [int(x) for x in (dynamic_place.get("plausible_destination_ids") or []) if x]
            if plausible_ids and rec_status in {"AMBIGUOUS_LOCATION", "RECOGNIZED_OUTSIDE_DB"}:
                plausible_set = set(plausible_ids)
                confirm_hubs = [h for h in all_hubs if h.id in plausible_set] or all_hubs

            d_coords = validate_coordinates(dynamic_place.get("latitude"), dynamic_place.get("longitude"))
            if d_coords:
                map_points.append(
                    {
                        "id": "dynamic-primary",
                        "is_primary": True,
                        "name": dynamic_place.get("landmark_name") or "Recognized Location",
                        "lat": d_coords[0],
                        "lon": d_coords[1],
                        "url": dynamic_place.get("official_url") or "",
                    }
                )
                for idx, sp in enumerate((dynamic_place.get("dynamic_nearby_spots") or [])[:6], start=1):
                    sc = validate_coordinates(sp.get("latitude"), sp.get("longitude"))
                    if sc:
                        map_points.append(
                            {
                                "id": f"dyn-spot-{idx}",
                                "name": sp.get("name") or "Nearby attraction",
                                "lat": sc[0],
                                "lon": sc[1],
                                "category": sp.get("category") or "Attraction",
                                "distance_km": sp.get("distance_km"),
                            }
                        )
                for idx, h in enumerate((dynamic_place.get("dynamic_hotels") or [])[:4], start=1):
                    hc = validate_coordinates(h.get("lat"), h.get("lon"))
                    if hc:
                        map_points.append(
                            {
                                "id": f"hotel-{idx}",
                                "name": h.get("name") or "Hotel",
                                "lat": hc[0],
                                "lon": hc[1],
                                "category": h.get("category") or "Hotel",
                                "distance_km": h.get("distance_km"),
                            }
                        )
                for idx, tr in enumerate((dynamic_place.get("dynamic_transit") or [])[:4], start=1):
                    tc = validate_coordinates(tr.get("lat"), tr.get("lon"))
                    if tc:
                        map_points.append(
                            {
                                "id": f"transit-{idx}",
                                "name": tr.get("name") or "Transit",
                                "lat": tc[0],
                                "lon": tc[1],
                                "category": tr.get("category") or "Transit",
                                "distance_km": tr.get("distance_km"),
                            }
                        )

        live_transport: dict[str, Any] = {}
        if active_dest and not app.config.get("TESTING"):
            try:
                live_transport = fetch_enriched_transportation(
                    active_dest.name,
                    "",
                    active_dest.latitude,
                    active_dest.longitude,
                    description=active_dest.description or "",
                )
            except Exception:
                live_transport = {}

        enrichment_status: dict[str, str] = {"attractions": "ok", "hotels": "ok", "transport": "ok"}
        if dynamic_place and not active_dest:
            stored_status = dynamic_place.get("enrichment_status")
            if isinstance(stored_status, dict) and stored_status:
                enrichment_status = {
                    "attractions": str(stored_status.get("attractions") or "empty"),
                    "hotels": str(stored_status.get("hotels") or "empty"),
                    "transport": str(stored_status.get("transport") or "empty"),
                }
            elif validate_coordinates(dynamic_place.get("latitude"), dynamic_place.get("longitude")) is None:
                enrichment_status = {"attractions": "no_coords", "hotels": "no_coords", "transport": "no_coords"}

        return render_template(
            "recommendations.html",
            analysis=analysis,
            upload=upload_row,
            upload_display_url=upload_display_url,
            upload_photo_unavailable=upload_photo_unavailable,
            active_dest=active_dest,
            recommendations=enriched_recs,
            dest_bundle=dest_bundle,
            all_hubs=confirm_hubs,
            show_confirm_dropdown=show_confirm_dropdown,
            dynamic_place=dynamic_place,
            enrichment_status=enrichment_status,
            live_transport=live_transport,
            map_points=map_points,
        )

    @app.route("/recommendations/<int:analysis_id>/retry-enrichment", methods=["POST"])
    @login_required
    def retry_enrichment(analysis_id: int):
        """Re-run geocoding and/or nearby POI lookups without repeating Gemini Vision inference."""
        user_id = session["user_id"]
        with get_db_session(app_session_factory) as db:
            analysis = db.get(ImageAnalysis, analysis_id)
            upload_row = db.get(UploadedImage, analysis.uploaded_image_id) if analysis else None
            if not analysis or not upload_row or upload_row.user_id != user_id:
                flash("Analysis record not found.", "error")
                return redirect(url_for("dashboard"))
            active_dest_id = analysis.confirmed_destination_id or analysis.predicted_destination_id
            active_dest = db.get(Destination, active_dest_id) if active_dest_id else None
            db.expunge_all()

        dynamic_place = _load_analysis_metadata(upload_folder, analysis_id, session_factory=app_session_factory) or {}
        if active_dest:
            flash("Destination is already matched to the verified catalog.", "info")
            return redirect(url_for("recommendations", analysis_id=analysis_id))

        landmark = str(dynamic_place.get("landmark_name") or "").strip()
        if not landmark:
            flash("No recognized landmark found yet. Please choose a destination or re-upload.", "error")
            return redirect(url_for("recommendations", analysis_id=analysis_id))

        valid = validate_coordinates(dynamic_place.get("latitude"), dynamic_place.get("longitude"))
        city = dynamic_place.get("city")
        district = dynamic_place.get("district")
        state = dynamic_place.get("state")
        country = dynamic_place.get("country")

        if not valid:
            loc_hint = ", ".join(x for x in [city, state, country] if x)
            verified_online = _verify_place_online(
                landmark,
                loc_hint,
                timeout_s=4.5,
                city=city,
                district=district,
                state=state,
                country=country,
            )
            geo = verified_online.get("geo")
            valid = validate_coordinates(geo.get("lat"), geo.get("lon")) if geo else None
            if valid:
                dynamic_place["latitude"], dynamic_place["longitude"] = valid
                dynamic_place["coordinate_precision"] = verified_online.get("coordinate_precision") or "exact"
                dynamic_place["verification_status"] = verified_online.get("verification_status") or "VERIFIED"
                if geo:
                    dynamic_place["city"] = geo.get("city") or city
                    dynamic_place["district"] = geo.get("district") or district
                    dynamic_place["state"] = geo.get("state") or state
                    dynamic_place["country"] = geo.get("country") or country
                if verified_online.get("wiki_extract"):
                    dynamic_place["description"] = verified_online["wiki_extract"]
                if verified_online.get("wiki_url"):
                    dynamic_place["official_url"] = verified_online["wiki_url"]

        if valid:
            bundle = enrich_location_bundle(
                landmark,
                str(dynamic_place.get("city") or ""),
                valid[0],
                valid[1],
                description=str(dynamic_place.get("description") or ""),
            )
            t_bundle = bundle.get("transport") or {}
            flat_transit = [
                item
                for cat in (t_bundle.get("categories") or [])
                for item in (cat.get("items") or [])
            ][:10]
            dynamic_place["dynamic_nearby_spots"] = bundle.get("attractions") or []
            dynamic_place["dynamic_hotels"] = bundle.get("hotels") or []
            dynamic_place["dynamic_transit"] = flat_transit
            dynamic_place["dynamic_transport"] = t_bundle
            dynamic_place["enrichment_status"] = dict(bundle.get("status") or {})
            _persist_analysis_metadata_dict(upload_folder, analysis_id, dynamic_place, session_factory=app_session_factory)
            flash("Updated verified coordinates and nearby travel recommendations.", "success")
        else:
            dynamic_place["verification_status"] = dynamic_place.get("verification_status") or "INFO_ONLY"
            dynamic_place["coordinate_precision"] = "none"
            dynamic_place["enrichment_status"] = {"attractions": "no_coords", "hotels": "no_coords", "transport": "no_coords"}
            _persist_analysis_metadata_dict(upload_folder, analysis_id, dynamic_place, session_factory=app_session_factory)
            flash("Coordinates could not be resolved automatically yet. You can select a nearby hub below.", "info")

        return redirect(url_for("recommendations", analysis_id=analysis_id))

    @app.route("/recommendations/<int:analysis_id>/confirm", methods=["POST"])
    @login_required
    def confirm_destination(analysis_id: int):
        user_id = session["user_id"]
        chosen_id = request.form.get("destination_id", type=int)
        if not chosen_id or chosen_id <= 0:
            flash("Please pick a valid destination from the list to confirm.", "error")
            return redirect(url_for("recommendations", analysis_id=analysis_id))

        with get_db_session(app_session_factory) as db:
            analysis = db.get(ImageAnalysis, analysis_id)
            upload_row = db.get(UploadedImage, analysis.uploaded_image_id) if analysis else None
            chosen_dest = db.get(Destination, chosen_id)

            if not analysis or not upload_row or upload_row.user_id != user_id or not chosen_dest:
                flash("Could not confirm destination.", "error")
                return redirect(url_for("dashboard"))

            analysis.confirmed_destination_id = chosen_dest.id
            analysis.needs_clarification = False

            # Clear old recommendation rows for this upload before recomputing around confirmed hub
            old_recs = db.scalars(
                select(Recommendation).where(
                    Recommendation.uploaded_image_id == upload_row.id,
                    Recommendation.user_id == user_id,
                )
            ).all()
            for old in old_recs:
                db.delete(old)
            db.flush()

            compute_recommendations(
                db,
                user_id=user_id,
                anchor_destination=chosen_dest,
                uploaded_image_id=upload_row.id,
                user_lat=upload_row.exif_lat,
                user_lon=upload_row.exif_lon,
            )
            flash(f"Confirmed location as {chosen_dest.name}. Updated nearby cluster!", "success")

        return redirect(url_for("recommendations", analysis_id=analysis_id))

    @app.route("/destination/<int:dest_id>")
    @login_required
    def destination_detail(dest_id: int):
        user_id = session["user_id"]
        radius_km = request.args.get("radius", default=120.0, type=float)
        radius_km = max(5.0, min(500.0, radius_km))

        with get_db_session(app_session_factory) as db:
            bundle = get_destination_details(db, dest_id, radius_km=radius_km)
            if not bundle:
                flash("Destination not found.", "error")
                return redirect(url_for("dashboard"))

            reviews_summary = get_destination_reviews_summary(db, dest_id, user_id)
            dest = bundle["destination"]
            _record_search_event(
                db,
                user_id=user_id,
                search_type="destination_view",
                query_text=dest.name,
                region_filter=dest.region,
                location_label=f"{dest.state}, {dest.country}",
                lat=dest.latitude,
                lon=dest.longitude,
            )
            map_points = [
                {
                    "id": dest.id,
                    "name": dest.name,
                    "lat": dest.latitude,
                    "lon": dest.longitude,
                    "is_primary": True,
                }
            ]
            for item in bundle["nearby_places"][:10]:
                d = item["destination"]
                map_points.append(
                    {
                        "id": d.id,
                        "name": d.name,
                        "lat": d.latitude,
                        "lon": d.longitude,
                        "distance_km": item["distance_km"],
                        "is_primary": False,
                        "url": url_for("destination_detail", dest_id=d.id),
                    }
                )
            for sp in bundle.get("nearby_spots", [])[:8]:
                map_points.append(
                    {
                        "id": f"spot-{sp.id}",
                        "name": sp.name,
                        "lat": sp.latitude,
                        "lon": sp.longitude,
                        "distance_km": sp.distance_km,
                        "is_primary": False,
                    }
                )

            db.expunge_all()

        return render_template(
            "destination.html",
            bundle=bundle,
            reviews_summary=reviews_summary,
            radius_km=int(radius_km),
            map_points=map_points,
        )

    @app.route("/destination/<int:dest_id>/review", methods=["POST"])
    @login_required
    def post_review(dest_id: int):
        user_id = session["user_id"]
        rating_value = request.form.get("rating", default=5, type=int)
        title = request.form.get("title", "")
        comment = request.form.get("comment", "")
        visit_date = request.form.get("visit_date") or datetime.now(timezone.utc).strftime("%Y-%m")

        with get_db_session(app_session_factory) as db:
            _, err = submit_review(
                db,
                user_id=user_id,
                destination_id=dest_id,
                rating_value=rating_value,
                title=title,
                comment=comment,
                visit_date=visit_date,
            )
            if err:
                flash(err, "error")
            else:
                flash("Thank you! Your review has been added and compared with community ratings.", "success")
        return redirect(url_for("destination_detail", dest_id=dest_id) + "#reviews")

    @app.route("/friends", methods=["GET", "POST"])
    @login_required
    def friends():
        user_id = session["user_id"]
        if request.method == "POST":
            action = request.form.get("action", "send")
            with get_db_session(app_session_factory) as db:
                if action == "send":
                    target = request.form.get("identifier", "")
                    ok, msg = send_friend_request(db, user_id, target)
                elif action == "cancel":
                    conn_id = request.form.get("connection_id", type=int)
                    ok, msg = cancel_friend_request(db, conn_id or 0, user_id)
                elif action == "remove":
                    conn_id = request.form.get("connection_id", type=int)
                    target_uid = request.form.get("target_user_id", type=int)
                    ok, msg = remove_friend_connection(
                        db, user_id, target_user_id=target_uid, connection_id=conn_id
                    )
                else:
                    conn_id = request.form.get("connection_id", type=int)
                    ok, msg = respond_friend_request(db, conn_id or 0, user_id, action)
                flash(msg, "success" if ok else "error")
            next_url = (request.form.get("next") or "").strip()
            if next_url.startswith("/friends"):
                return redirect(next_url)
            return redirect(url_for("friends"))

        with get_db_session(app_session_factory) as db:
            overview = get_friends_overview(db, user_id)
            db.expunge_all()
        return render_template("friends.html", overview=overview)

    @app.route("/friends/<username>", methods=["GET"])
    @login_required
    def friend_profile(username: str):
        user_id = session["user_id"]
        with get_db_session(app_session_factory) as db:
            profile_view = get_friend_profile_view(db, user_id, username)
            if not profile_view:
                abort(404)
            db.expunge_all()
        return render_template("friend_profile.html", view=profile_view)

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile():
        user_id = session["user_id"]
        if request.method == "POST":
            full_name = request.form.get("full_name", "")
            home_city = request.form.get("home_city", "")
            privacy_level = request.form.get("privacy_level", "friends")
            interests = request.form.getlist("interests")
            with get_db_session(app_session_factory) as db:
                update_user_preferences(db, user_id, full_name, interests, home_city, privacy_level)
            flash("Preferences updated.", "success")
            return redirect(url_for("profile"))

        return render_template("profile.html")

    @app.route("/api/saved", methods=["GET", "POST", "DELETE"])
    def api_saved_destinations():
        user_id = session.get("user_id")
        if not user_id:
            if request.method == "GET":
                return jsonify({"ok": True, "authenticated": False, "saved_ids": []})
            return jsonify({"ok": False, "error": "Please sign in to save destinations."}), 401

        with get_db_session(app_session_factory) as db:
            if request.method == "POST":
                payload = request.get_json(silent=True) or {}
                raw_ids = payload.get("destination_ids")
                if raw_ids is None and payload.get("destination_id") is not None:
                    raw_ids = [payload.get("destination_id")]
                action = str(payload.get("action") or "add").lower()
                dest_ids = []
                for item in (raw_ids or []):
                    try:
                        dest_ids.append(int(item))
                    except (TypeError, ValueError):
                        continue

                if dest_ids:
                    existing_rows = list(
                        db.scalars(
                            select(UserSavedDestination).where(
                                UserSavedDestination.user_id == user_id,
                                UserSavedDestination.destination_id.in_(dest_ids),
                            )
                        ).all()
                    )
                    existing_map = {row.destination_id: row for row in existing_rows}
                    valid_dest_ids = set(
                        db.scalars(select(Destination.id).where(Destination.id.in_(dest_ids))).all()
                    )
                    for did in dest_ids:
                        if did not in valid_dest_ids:
                            continue
                        if action == "remove" or (action == "toggle" and did in existing_map):
                            if did in existing_map:
                                db.delete(existing_map[did])
                        elif did not in existing_map:
                            db.add(UserSavedDestination(user_id=user_id, destination_id=did))
                    db.flush()

            elif request.method == "DELETE":
                payload = request.get_json(silent=True) or {}
                dest_id = payload.get("destination_id") or request.args.get("destination_id", type=int)
                try:
                    did = int(dest_id)
                except (TypeError, ValueError):
                    did = None
                if did is not None:
                    row = db.scalar(
                        select(UserSavedDestination).where(
                            UserSavedDestination.user_id == user_id,
                            UserSavedDestination.destination_id == did,
                        )
                    )
                    if row is not None:
                        db.delete(row)
                        db.flush()

            rows = list(
                db.scalars(
                    select(UserSavedDestination.destination_id)
                    .where(UserSavedDestination.user_id == user_id)
                    .order_by(UserSavedDestination.created_at.desc())
                ).all()
            )
        return jsonify({"ok": True, "authenticated": True, "saved_ids": [str(r) for r in rows]})

    @app.route("/api/activity/search", methods=["POST"])
    def api_log_search_activity():
        user_id = session.get("user_id")
        if not user_id:
            return jsonify({"ok": True, "logged": False})
        payload = request.get_json(silent=True) or {}
        query_text = str(payload.get("query_text") or "").strip()
        region_filter = str(payload.get("region_filter") or "").strip()
        search_type = str(payload.get("search_type") or "directory").strip()
        if not query_text:
            return jsonify({"ok": True, "logged": False})
        geo = _extract_request_geo()
        with get_db_session(app_session_factory) as db:
            _record_search_event(
                db,
                user_id=user_id,
                search_type=search_type,
                query_text=query_text,
                region_filter=region_filter,
                location_label=", ".join(x for x in [geo["city"], geo["country"]] if x) or geo["location_source"],
                lat=geo["latitude"],
                lon=geo["longitude"],
            )
        return jsonify({"ok": True, "logged": True})

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        """Legacy admin-login route preserved as a clean redirect to the unified /login page."""
        return redirect(url_for("login"))

    @app.route("/admin")
    def admin_dashboard():
        with get_db_session(app_session_factory) as db:
            admin_user, reason = admin_session_guard(db)
            if not admin_user:
                if reason == "forbidden":
                    abort(403)
                if reason == "expired":
                    flash("Administrator session expired. Please sign in again.", "info")
                else:
                    flash("Please sign in with an administrator account to continue.", "info")
                return redirect(url_for("login"))

            stats = {
                "destinations": db.scalar(select(func.count(Destination.id))) or 0,
                "nearby_spots": db.scalar(select(func.count(NearbySpot.id))) or 0,
                "amenities": db.scalar(select(func.count(LocalAmenity.id))) or 0,
                "transit_routes": db.scalar(select(func.count(TransitRoute.id))) or 0,
                "users": db.scalar(select(func.count(User.id))) or 0,
                "uploads": db.scalar(select(func.count(UploadedImage.id))) or 0,
                "analyses": db.scalar(select(func.count(ImageAnalysis.id))) or 0,
                "login_logs": db.scalar(select(func.count(UserLoginLog.id))) or 0,
                "search_logs": db.scalar(select(func.count(UserSearchLog.id))) or 0,
            }

            all_destinations_rows = list(
                db.scalars(select(Destination).order_by(Destination.id.asc())).all()
            )
            dest_name_map = {d.id: d.name for d in all_destinations_rows}
            spot_counts = dict(
                db.execute(
                    select(NearbySpot.destination_id, func.count(NearbySpot.id)).group_by(
                        NearbySpot.destination_id
                    )
                ).all()
            )
            amenity_counts = dict(
                db.execute(
                    select(LocalAmenity.destination_id, func.count(LocalAmenity.id)).group_by(
                        LocalAmenity.destination_id
                    )
                ).all()
            )
            transit_counts = dict(
                db.execute(
                    select(TransitRoute.origin_destination_id, func.count(TransitRoute.id)).group_by(
                        TransitRoute.origin_destination_id
                    )
                ).all()
            )
            destination_catalog = [
                {
                    "id": d.id,
                    "name": d.name,
                    "state": d.state,
                    "region": d.region,
                    "category": d.category,
                    "avg_rating": d.avg_rating,
                    "latitude": d.latitude,
                    "longitude": d.longitude,
                    "best_season": d.best_season,
                    "image_url": d.image_url,
                    "spots": spot_counts.get(d.id, 0),
                    "amenities": amenity_counts.get(d.id, 0),
                    "transit": transit_counts.get(d.id, 0),
                }
                for d in all_destinations_rows
            ]

            users_list = list(
                db.scalars(select(User).order_by(User.id.asc()).limit(100)).all()
            )
            user_map = {u.id: u for u in users_list}
            profiles_map = {
                p.user_id: p for p in db.scalars(select(UserProfile)).all()
            }
            saved_counts = dict(
                db.execute(
                    select(UserSavedDestination.user_id, func.count(UserSavedDestination.id)).group_by(
                        UserSavedDestination.user_id
                    )
                ).all()
            )

            all_login_logs = list(
                db.scalars(select(UserLoginLog).order_by(UserLoginLog.id.desc()).limit(120)).all()
            )
            all_search_logs = list(
                db.scalars(select(UserSearchLog).order_by(UserSearchLog.id.desc()).limit(120)).all()
            )
            all_uploads = list(
                db.scalars(select(UploadedImage).order_by(UploadedImage.id.desc()).limit(100)).all()
            )
            upload_map = {up.id: up for up in all_uploads}
            all_analyses = list(
                db.scalars(select(ImageAnalysis).order_by(ImageAnalysis.id.desc()).limit(60)).all()
            )
            meta_rows = list(
                db.scalars(
                    select(AnalysisMetadata).where(
                        AnalysisMetadata.analysis_id.in_([a.id for a in all_analyses])
                    )
                ).all()
            ) if all_analyses else []
            meta_map: dict[int, dict[str, Any]] = {}
            for m in meta_rows:
                try:
                    meta_map[m.analysis_id] = json.loads(m.payload_json or "{}")
                except ValueError:
                    meta_map[m.analysis_id] = {}

            def _format_loc(city: str, region: str, country: str, lat: float | None, lon: float | None, source: str) -> str:
                parts = [p for p in [city, region, country] if p]
                base = ", ".join(parts) if parts else ("Localhost" if source == "local" else "Unknown")
                if lat is not None and lon is not None:
                    return f"{base} ({lat:.3f}, {lon:.3f})"
                return base

            recent_analyses = []
            for row in all_analyses[:25]:
                up = upload_map.get(row.uploaded_image_id)
                owner = user_map.get(up.user_id) if up else None
                meta = meta_map.get(row.id, {})
                dest_id = row.confirmed_destination_id or row.predicted_destination_id
                dest_label = dest_name_map.get(dest_id) if dest_id else (meta.get("landmark_name") or "Unidentified")
                photo_src = ""
                if up:
                    if up.file_path and (up.file_path.startswith(("http://", "https://")) or (upload_folder / Path(up.file_path).name).is_file()):
                        photo_src = up.file_path
                    elif up.thumbnail_data:
                        photo_src = url_for("serve_upload_photo", upload_id=up.id)
                recent_analyses.append(
                    {
                        "id": row.id,
                        "username": owner.username if owner else "—",
                        "photo_src": photo_src,
                        "place_name": dest_label,
                        "visual_confidence": meta.get("visual_confidence"),
                        "model_used": row.model_used,
                        "predicted_destination_id": dest_id,
                        "confidence_score": row.confidence_score,
                        "needs_clarification": row.needs_clarification,
                        "verification_status": meta.get("verification_status") or ("DB_MATCHED" if dest_id else "REVIEW"),
                        "created_at": row.created_at,
                    }
                )

            login_rows = [
                {
                    "id": lg.id,
                    "username": user_map[lg.user_id].username if lg.user_id in user_map else lg.identifier,
                    "identifier": lg.identifier,
                    "status": lg.status,
                    "location": _format_loc(lg.city, lg.region, lg.country, lg.latitude, lg.longitude, lg.location_source),
                    "source": lg.location_source,
                    "ip_address": lg.ip_address,
                    "created_at": lg.created_at.strftime("%Y-%m-%d %H:%M") if lg.created_at else "—",
                }
                for lg in all_login_logs[:40]
            ]

            search_rows = [
                {
                    "id": sr.id,
                    "username": user_map[sr.user_id].username if sr.user_id in user_map else "Guest",
                    "search_type": sr.search_type,
                    "query_text": sr.query_text,
                    "region_filter": sr.region_filter or "—",
                    "location_label": sr.location_label or "—",
                    "created_at": sr.created_at.strftime("%Y-%m-%d %H:%M") if sr.created_at else "—",
                }
                for sr in all_search_logs[:40]
            ]

            account_rows = []
            for u in users_list:
                prof = profiles_map.get(u.id)
                u_logins = [lg for lg in all_login_logs if lg.user_id == u.id]
                latest_lg = u_logins[0] if u_logins else None
                u_searches = [sr for sr in all_search_logs if sr.user_id == u.id]
                u_uploads = [up for up in all_uploads if up.user_id == u.id]
                u_analyses = [a for a in recent_analyses if a["username"] == u.username]
                account_rows.append(
                    {
                        "id": u.id,
                        "username": u.username,
                        "full_name": (prof.full_name if prof and prof.full_name else "—"),
                        "masked_email": mask_email(u.email),
                        "role": u.role,
                        "home_city": (prof.home_city if prof and prof.home_city else "—"),
                        "interests": (prof.preferred_categories if prof and prof.preferred_categories else "—"),
                        "privacy_level": (prof.privacy_level if prof else "friends"),
                        "saved_count": saved_counts.get(u.id, 0),
                        "last_location": (
                            _format_loc(
                                latest_lg.city,
                                latest_lg.region,
                                latest_lg.country,
                                latest_lg.latitude,
                                latest_lg.longitude,
                                latest_lg.location_source,
                            )
                            if latest_lg
                            else ((prof.home_city if prof and prof.home_city else "No logins logged yet"))
                        ),
                        "last_ip": latest_lg.ip_address if latest_lg else "—",
                        "last_seen": latest_lg.created_at.strftime("%Y-%m-%d %H:%M") if (latest_lg and latest_lg.created_at) else "—",
                        "search_count": len(u_searches),
                        "recent_searches": [sr.query_text for sr in u_searches[:4]],
                        "upload_count": len(u_uploads),
                        "recent_photos": u_analyses[:3],
                        "created_at": u.created_at.strftime("%Y-%m-%d") if u.created_at else "—",
                    }
                )

            db_dialect = db.bind.dialect.name.upper() if db.bind else "SQL"
            db.expunge_all()

        sys_info = {
            "gemini_model": app.config.get("GEMINI_MODEL", Config.GEMINI_MODEL),
            "threshold": app.config.get("CONFIDENCE_THRESHOLD", Config.CONFIDENCE_THRESHOLD),
            "db_dialect": db_dialect,
            "gemini_configured": bool(app.config.get("GEMINI_API_KEY", Config.GEMINI_API_KEY)),
            "blob_configured": is_blob_storage_configured(),
        }
        return render_template(
            "admin_dashboard.html",
            admin_user=admin_user,
            stats=stats,
            recent_analyses=recent_analyses,
            account_rows=account_rows,
            login_rows=login_rows,
            search_rows=search_rows,
            destination_catalog=destination_catalog,
            sys_info=sys_info,
            csrf_token=get_admin_csrf_token(),
            session_minutes=max(5, int(app.config.get("ADMIN_SESSION_TIMEOUT_MINUTES", 30))),
        )

    @app.route("/admin/logout", methods=["POST"])
    def admin_logout():
        if not validate_admin_csrf(request.form.get("_csrf_token")):
            abort(403)
        session.clear()
        flash("Signed out securely.", "info")
        return redirect(url_for("login"))

    @app.route("/api/chatbot/history", methods=["GET"])
    def chatbot_history():
        sid = get_or_create_chatbot_sid()
        csrf_token = get_chatbot_csrf_token()
        history = chatbot_store.get_history(sid)
        api_key = (app.config.get("SARVAM_API_KEY") or "").strip()
        return jsonify(
            {
                "ok": True,
                "configured": bool(api_key),
                "model": app.config.get("SARVAM_MODEL", Config.SARVAM_MODEL),
                "stt_model": app.config.get("SARVAM_STT_MODEL", Config.SARVAM_STT_MODEL),
                "tts_model": app.config.get("SARVAM_TTS_MODEL", Config.SARVAM_TTS_MODEL),
                "tts_speaker": app.config.get("SARVAM_TTS_SPEAKER", Config.SARVAM_TTS_SPEAKER),
                "csrf_token": csrf_token,
                "max_input_chars": int(
                    app.config.get("CHATBOT_MAX_INPUT_CHARS", Config.CHATBOT_MAX_INPUT_CHARS)
                ),
                "languages": list(CHATBOT_LANGUAGES),
                "routes": get_public_route_registry(),
                "history": history,
            }
        )

    @app.route("/api/chatbot/message", methods=["POST"])
    def chatbot_message():
        if not validate_chatbot_csrf(request.headers.get("X-CSRF-Token")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "csrf_invalid",
                        "error": "Chat session expired. Please refresh and try again.",
                    }
                ),
                403,
            )

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "invalid_json",
                        "error": "Invalid request payload.",
                    }
                ),
                400,
            )

        sid = get_or_create_chatbot_sid()
        rate_limit = int(
            app.config.get("CHATBOT_RATE_LIMIT_PER_MIN", Config.CHATBOT_RATE_LIMIT_PER_MIN)
        )
        client_key = f"{request.remote_addr or 'local'}:{sid}"
        retry_after = CHATBOT_RATE_LIMITER.check_and_record(client_key, rate_limit)
        if retry_after > 0:
            resp = jsonify(
                {
                    "ok": False,
                    "code": "rate_limited",
                    "error": f"You are sending messages too quickly. Please wait {retry_after}s.",
                    "retry_after": retry_after,
                }
            )
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp

        is_authenticated = bool(g.current_user)
        is_admin = False
        if is_authenticated and session.get("admin_user_id"):
            with get_db_session(app_session_factory) as db:
                adm_user, _ = admin_session_guard(db)
                is_admin = bool(adm_user)
                db.expunge_all()

        result = process_chatbot_turn(
            sid=sid,
            raw_message=payload.get("message"),
            language_hint=str(payload.get("language_hint") or "auto").strip().lower(),
            page_context=payload.get("page_context"),
            api_key=(app.config.get("SARVAM_API_KEY") or "").strip(),
            api_url=str(app.config.get("SARVAM_API_URL", Config.SARVAM_API_URL)).strip(),
            model=str(app.config.get("SARVAM_MODEL", Config.SARVAM_MODEL)).strip(),
            timeout_seconds=float(
                app.config.get("SARVAM_TIMEOUT_SECONDS", Config.SARVAM_TIMEOUT_SECONDS)
            ),
            temperature=float(app.config.get("SARVAM_TEMPERATURE", Config.SARVAM_TEMPERATURE)),
            max_tokens=int(app.config.get("SARVAM_MAX_TOKENS", Config.SARVAM_MAX_TOKENS)),
            max_history_turns=int(
                app.config.get("CHATBOT_MAX_HISTORY_TURNS", Config.CHATBOT_MAX_HISTORY_TURNS)
            ),
            max_input_chars=int(
                app.config.get("CHATBOT_MAX_INPUT_CHARS", Config.CHATBOT_MAX_INPUT_CHARS)
            ),
            is_authenticated=is_authenticated,
            is_admin=is_admin,
            store=chatbot_store,
        )

        if not result.ok:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": result.error_code,
                        "error": result.error_message,
                    }
                ),
                result.http_status,
            )

        if result.ok and is_authenticated and session.get("user_id"):
            with get_db_session(app_session_factory) as db:
                _record_search_event(
                    db,
                    user_id=session["user_id"],
                    search_type="chatbot",
                    query_text=str(payload.get("message") or "")[:300],
                    location_label=str((payload.get("page_context") or {}).get("path") or "/"),
                )

        return jsonify(
            {
                "ok": True,
                "model": result.model,
                "reply": result.assistant_message,
                "navigation": result.navigation,
                "history_count": result.history_count,
            }
        )

    @app.route("/api/chatbot/transcribe", methods=["POST"])
    def chatbot_transcribe():
        if not validate_chatbot_csrf(request.headers.get("X-CSRF-Token")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "csrf_invalid",
                        "error": "Chat session expired. Please refresh and try again.",
                    }
                ),
                403,
            )

        sid = get_or_create_chatbot_sid()
        rate_limit = int(
            app.config.get("CHATBOT_RATE_LIMIT_PER_MIN", Config.CHATBOT_RATE_LIMIT_PER_MIN)
        )
        client_key = f"{request.remote_addr or 'local'}:{sid}"
        retry_after = CHATBOT_RATE_LIMITER.check_and_record(client_key, rate_limit)
        if retry_after > 0:
            resp = jsonify(
                {
                    "ok": False,
                    "code": "rate_limited",
                    "error": f"Voice requests are limited. Please wait {retry_after}s.",
                    "retry_after": retry_after,
                }
            )
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp

        audio_file = request.files.get("audio")
        if not audio_file:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "missing_audio",
                        "error": "No audio recording was provided.",
                    }
                ),
                400,
            )

        max_bytes = int(app.config.get("SARVAM_STT_MAX_BYTES", Config.SARVAM_STT_MAX_BYTES))
        audio_bytes = audio_file.read(max_bytes + 1)
        if len(audio_bytes) > max_bytes:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "audio_too_large",
                        "error": "Recording exceeded the maximum allowed audio size (5 MB / 30 seconds).",
                    }
                ),
                413,
            )

        result = transcribe_audio_with_sarvam(
            audio_bytes=audio_bytes,
            content_type=audio_file.mimetype or "",
            language_hint=str(request.form.get("language_hint") or "auto").strip().lower(),
            api_key=(app.config.get("SARVAM_API_KEY") or "").strip(),
            stt_url=str(app.config.get("SARVAM_STT_URL", Config.SARVAM_STT_URL)).strip(),
            stt_model=str(app.config.get("SARVAM_STT_MODEL", Config.SARVAM_STT_MODEL)).strip(),
            stt_mode=str(app.config.get("SARVAM_STT_MODE", Config.SARVAM_STT_MODE)).strip(),
            timeout_seconds=float(
                app.config.get("SARVAM_STT_TIMEOUT_SECONDS", Config.SARVAM_STT_TIMEOUT_SECONDS)
            ),
            max_bytes=max_bytes,
            original_filename=audio_file.filename or "",
        )

        if not result.ok:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": result.error_code,
                        "error": result.error_message,
                    }
                ),
                result.http_status,
            )

        return jsonify(
            {
                "ok": True,
                "transcript": result.transcript,
                "detected_language": result.detected_language,
                "model": result.model,
            }
        )

    @app.route("/api/chatbot/tts", methods=["POST"])
    def chatbot_tts():
        if not validate_chatbot_csrf(request.headers.get("X-CSRF-Token")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "csrf_invalid",
                        "error": "Chat session expired. Please refresh and try again.",
                    }
                ),
                403,
            )

        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "invalid_json",
                        "error": "Invalid TTS request payload.",
                    }
                ),
                400,
            )

        sid = get_or_create_chatbot_sid()
        base_limit = int(
            app.config.get("CHATBOT_RATE_LIMIT_PER_MIN", Config.CHATBOT_RATE_LIMIT_PER_MIN)
        )
        tts_limit = int(app.config.get("CHATBOT_TTS_RATE_LIMIT_PER_MIN", max(35, base_limit * 2)))
        client_key = f"{request.remote_addr or 'local'}:{sid}"
        retry_after = CHATBOT_TTS_RATE_LIMITER.check_and_record(client_key, tts_limit)
        if retry_after > 0:
            resp = jsonify(
                {
                    "ok": False,
                    "code": "rate_limited",
                    "error": f"Voice synthesis limit reached. Please wait {retry_after}s.",
                    "retry_after": retry_after,
                }
            )
            resp.status_code = 429
            resp.headers["Retry-After"] = str(retry_after)
            return resp

        result = synthesize_speech_with_sarvam(
            raw_text=payload.get("text"),
            language_hint=str(payload.get("language_hint") or "auto").strip().lower(),
            api_key=(app.config.get("SARVAM_API_KEY") or "").strip(),
            tts_url=str(app.config.get("SARVAM_TTS_URL", Config.SARVAM_TTS_URL)).strip(),
            tts_model=str(app.config.get("SARVAM_TTS_MODEL", Config.SARVAM_TTS_MODEL)).strip(),
            tts_speaker=str(app.config.get("SARVAM_TTS_SPEAKER", Config.SARVAM_TTS_SPEAKER)).strip(),
            pace=float(app.config.get("SARVAM_TTS_PACE", Config.SARVAM_TTS_PACE)),
            temperature=float(
                app.config.get("SARVAM_TTS_TEMPERATURE", Config.SARVAM_TTS_TEMPERATURE)
            ),
            codec=str(app.config.get("SARVAM_TTS_CODEC", Config.SARVAM_TTS_CODEC)).strip().lower(),
            sample_rate=int(
                app.config.get("SARVAM_TTS_SAMPLE_RATE", Config.SARVAM_TTS_SAMPLE_RATE)
            ),
            timeout_seconds=float(
                app.config.get("SARVAM_TTS_TIMEOUT_SECONDS", Config.SARVAM_TTS_TIMEOUT_SECONDS)
            ),
            max_chars=int(app.config.get("SARVAM_TTS_MAX_CHARS", Config.SARVAM_TTS_MAX_CHARS)),
        )

        if not result.ok:
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": result.error_code,
                        "error": result.error_message,
                    }
                ),
                result.http_status,
            )

        return jsonify(
            {
                "ok": True,
                "audio_base64": result.audio_base64,
                "content_type": result.content_type,
                "language_code": result.language_code,
                "model": result.model,
                "speaker": result.speaker,
                "cached": result.cached,
            }
        )

    @app.route("/api/chatbot/clear", methods=["POST"])
    def chatbot_clear():
        if not validate_chatbot_csrf(request.headers.get("X-CSRF-Token")):
            return (
                jsonify(
                    {
                        "ok": False,
                        "code": "csrf_invalid",
                        "error": "Chat session expired. Please refresh and try again.",
                    }
                ),
                403,
            )
        sid = get_or_create_chatbot_sid()
        chatbot_store.clear(sid)
        return jsonify({"ok": True, "history": []})

    return app


def _find_exclusive_free_port(candidates: list[int]) -> int:
    """Bind with SO_EXCLUSIVEADDRUSE on Windows so no existing process can shadow our port."""
    import socket

    for port in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", port))
            return port
        except OSError:
            continue
        finally:
            sock.close()
    raise RuntimeError("No free exclusive local port found.")


app = create_app()

if __name__ == "__main__":
    chosen_port = _find_exclusive_free_port([5891, 5892, 5893, 5894, 5895, 8765, 8766])
    print(f"Starting Destinex AI exclusively on http://127.0.0.1:{chosen_port}", flush=True)
    app.run(debug=False, use_reloader=False, host="127.0.0.1", port=chosen_port)
