"""End-to-end tests for Travel Recommendation System (YatraLens)."""

from __future__ import annotations

import sys
from fractions import Fraction
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import create_app  # noqa: E402
from modules.geolocation import extract_exif_gps_from_image, haversine_km  # noqa: E402
from modules.image_processing import validate_public_image_url  # noqa: E402


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_travel.db"
    upload_dir = tmp_path / "uploads"
    app = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": f"sqlite:///{db_file.as_posix()}",
            "UPLOAD_FOLDER": upload_dir,
            "SECRET_KEY": "test-secret-key",
        }
    )
    with app.test_client() as test_client:
        yield test_client


def _make_sample_png_bytes(color=(180, 95, 45)) -> BytesIO:
    buf = BytesIO()
    img = Image.new("RGB", (320, 240), color)
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def _make_jpeg_with_tirupati_exif() -> Image.Image:
    img = Image.new("RGB", (320, 240), (200, 120, 60))
    exif = Image.Exif()
    gps_ifd = {
        1: "N",
        2: (Fraction(13, 1), Fraction(41, 1), Fraction(0, 1)),  # 13.683333 N
        3: "E",
        4: (Fraction(79, 1), Fraction(20, 1), Fraction(50, 1)),  # 79.347222 E
    }
    exif[0x8825] = gps_ifd
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)
    return Image.open(buf)


def test_landing_and_auth_flow(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"Destinex AI" in res.data
    assert b"Tirumala Sri Venkateswara Temple" in res.data
    assert b"Golden Temple Sri Harmandir Sahib" in res.data

    # Protected route redirects to login when unauthenticated
    dash_unauth = client.get("/dashboard", follow_redirects=False)
    assert dash_unauth.status_code == 302
    assert "/login" in dash_unauth.headers["Location"]

    # Register new user
    reg = client.post(
        "/register",
        data={
            "username": "kiran_dev",
            "email": "kiran@example.com",
            "password": "password123",
            "full_name": "Kiran Kumar",
            "home_city": "Tirupati",
            "interests": ["temple", "waterfall"],
        },
        follow_redirects=True,
    )
    assert reg.status_code == 200
    assert b"kiran_dev" in reg.data

    # Profile page loads cleanly with detached user + profile
    prof = client.get("/profile")
    assert prof.status_code == 200
    assert b"Kiran Kumar" in prof.data


def test_ssrf_url_validation_blocks_internal_targets():
    for blocked in [
        "http://127.0.0.1/admin.png",
        "http://localhost:5000/test.jpg",
        "http://192.168.1.10/photo.jpg",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
    ]:
        ok, err = validate_public_image_url(blocked)
        assert not ok
        assert err


def test_exif_gps_and_haversine():
    with _make_jpeg_with_tirupati_exif() as img:
        lat, lon = extract_exif_gps_from_image(img)
    assert lat is not None and lon is not None
    assert abs(lat - 13.683333) < 0.01
    assert abs(lon - 79.347222) < 0.01
    dist = haversine_km(13.6833, 79.3472, 13.7024, 79.3548)
    assert 1.5 <= dist <= 3.5


def test_photo_upload_no_exif_surfaces_tirupati_cluster(client):
    # Sign in as seeded user Asha (friend with Rahul)
    login = client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )
    assert login.status_code == 200

    # Upload a stripped-EXIF PNG with browser coordinates near Tirupati & scene hint
    upload_res = client.post(
        "/upload",
        data={
            "photo": (_make_sample_png_bytes(), "tirupati_trip.png"),
            "browser_lat": "13.6800",
            "browser_lon": "79.3500",
            "scene_hint": "Tirupati temple",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert upload_res.status_code == 200
    assert b"Gemini" in upload_res.data
    assert b"Tirumala Sri Venkateswara Temple" in upload_res.data
    assert b"Japali Teertham" in upload_res.data
    assert b"Papavinasam Teertham" in upload_res.data


def test_destination_tabs_reviews_and_friends(client):
    client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )

    # Destination detail page includes sub-places, hotels/food, transit routes, and reviews
    detail = client.get("/destination/1")
    assert detail.status_code == 200
    assert b"Japali Teertham" in detail.data
    assert b"Marasa Sarovar Premiere" in detail.data
    assert b"APSRTC Sapthagiri" in detail.data
    assert b"Tirupati Railway Station (TPTY)" in detail.data

    # Submit a new review
    rev = client.post(
        "/destination/1/review",
        data={
            "rating": "5",
            "title": "Clean uphill shuttle and peaceful darshan",
            "comment": "Very well organized queue and scenic hill road.",
        },
        follow_redirects=True,
    )
    assert rev.status_code == 200
    assert b"Clean uphill shuttle and peaceful darshan" in rev.data

    # Friends page loads seeded connection (rahul)
    friends = client.get("/friends")
    assert friends.status_code == 200
    assert b"rahul" in friends.data


def test_all_50_locations_have_clusters_veg_nonveg_transit_and_reviews(client):
    from database.models import Destination, Review
    from modules.recommendation import get_destination_details
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker

    client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )

    # Check Taj Mahal (/destination/18) displays nearby spots, Veg/Non-Veg counts, bus/rail hubs & reviews
    taj_res = client.get("/destination/18")
    assert taj_res.status_code == 200
    assert b"Mehtab Bagh" in taj_res.data
    assert b"Pure Veg:" in taj_res.data
    assert b"Non-Veg / Multi:" in taj_res.data
    assert b"Agra ISBT &amp; Idgah Bus Terminal" in taj_res.data or b"Agra ISBT" in taj_res.data
    assert b"Best visited during" in taj_res.data

    # Check every single one of all 50 destinations has real (non-generic) amenities, transit, nearby spots with images & reviews
    db_url = client.application.config["DATABASE_URL"]
    eng = create_engine(db_url)
    SessionLocal = sessionmaker(bind=eng)
    with SessionLocal() as db:
        all_dests = list(db.scalars(select(Destination).order_by(Destination.id)).all())
        assert len(all_dests) == 50
        for d in all_dests:
            bundle = get_destination_details(db, d.id, radius_km=120.0)
            assert bundle["total_nearby_count"] >= 3, f"{d.name} low nearby count"
            assert all(sp.image_url for sp in bundle["nearby_spots"]), f"{d.name} missing nearby spot image_url"
            assert len(bundle["transit_routes"]) >= 2, f"{d.name} missing transit"
            assert not any("Nearest Bus Stop" in t.boarding_point for t in bundle["transit_routes"]), f"{d.name} generic transit"
            assert len(bundle["hotels"]) >= 2, f"{d.name} missing hotels"
            assert len(bundle["food_spots"]) >= 3, f"{d.name} missing dining"
            assert not any("Annapoorna Pure Veg Bhavan" in f.name for f in bundle["food_spots"]), f"{d.name} generic dining"
            assert bundle["pure_veg_count"] >= 2, f"{d.name} missing veg spots"
            rev_count = db.query(Review).filter(Review.destination_id == d.id).count()
            assert rev_count >= 2, f"{d.name} missing reviews"


def test_clarification_confirm_and_friend_request_flow(client):
    # Register a new user and send a friend request to asha
    client.post(
        "/register",
        data={
            "username": "meera",
            "email": "meera@example.com",
            "password": "password123",
        },
        follow_redirects=True,
    )
    req_res = client.post(
        "/friends",
        data={"action": "send", "identifier": "asha"},
        follow_redirects=True,
    )
    assert req_res.status_code == 200
    assert b"Friend request sent to asha" in req_res.data

    # Upload an ambiguous flat image with no hint/GPS, then confirm Tirupati manually
    up = client.post(
        "/upload",
        data={"photo": (_make_sample_png_bytes((120, 120, 120)), "mystery.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert up.status_code == 302
    rec_url = up.headers["Location"]
    analysis_id = int(rec_url.rstrip("/").split("/")[-1])

    conf = client.post(
        f"/recommendations/{analysis_id}/confirm",
        data={"destination_id": "1"},
        follow_redirects=True,
    )
    assert conf.status_code == 200
    assert b"Tirumala Sri Venkateswara Temple" in conf.data
    assert b"Japali Teertham" in conf.data


def test_persistent_sessions_saved_destinations_and_analysis_metadata(tmp_path):
    from database.models import AnalysisMetadata, AppSession, UserSavedDestination
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker

    db_file = tmp_path / "persist_test.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    upload_dir = tmp_path / "uploads"

    app1 = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "UPLOAD_FOLDER": upload_dir,
            "GEMINI_API_KEY": "",
        }
    )
    c1 = app1.test_client()

    # Register & login persists in AppSession table
    reg = c1.post(
        "/register",
        data={"username": "kiran", "email": "kiran@example.com", "password": "password123"},
        follow_redirects=False,
    )
    assert reg.status_code == 302

    # Save destinations in DB
    save_res = c1.post("/api/saved", json={"destination_ids": [1, 18], "action": "add"})
    assert save_res.status_code == 200
    payload = save_res.get_json()
    assert payload["authenticated"] is True
    assert set(payload["saved_ids"]) == {"1", "18"}

    # Remove one destination
    del_res = c1.post("/api/saved", json={"destination_id": 1, "action": "remove"})
    assert del_res.status_code == 200
    assert del_res.get_json()["saved_ids"] == ["18"]

    # Upload photo -> AnalysisMetadata persists in DB even if /tmp JSON & memory cache vanish
    up = c1.post(
        "/upload",
        data={"photo": (_make_sample_png_bytes((90, 130, 170)), "coastal.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert up.status_code == 302
    analysis_id = int(up.headers["Location"].rstrip("/").split("/")[-1])

    eng = create_engine(db_url)
    SessionLocal = sessionmaker(bind=eng)
    with SessionLocal() as db:
        assert len(list(db.scalars(select(AppSession)).all())) >= 1
        assert len(list(db.scalars(select(UserSavedDestination)).all())) == 1
        meta_row = db.get(AnalysisMetadata, analysis_id)
        assert meta_row is not None

    # Simulate cold start with a fresh Flask app pointing at same DB and capture cookie
    ck = c1.get_cookie(app1.config.get("SESSION_COOKIE_NAME", "session"))
    assert ck is not None

    app2 = create_app(
        {
            "TESTING": True,
            "DATABASE_URL": db_url,
            "UPLOAD_FOLDER": tmp_path / "other_uploads",
            "GEMINI_API_KEY": "",
        }
    )
    c2 = app2.test_client()
    c2.set_cookie(ck.key, ck.value)
    dash = c2.get("/dashboard")
    assert dash.status_code == 200
    assert b"kiran" in dash.data

    saved_after_restart = c2.get("/api/saved").get_json()
    assert saved_after_restart["saved_ids"] == ["18"]


def test_friend_profile_privacy_and_lifecycle(client):
    # Create users with different privacy levels
    client.post(
        "/register",
        data={"username": "priya", "email": "priya@example.com", "password": "password123"},
        follow_redirects=True,
    )
    client.post(
        "/profile",
        data={"full_name": "Priya Nair", "home_city": "Kochi", "privacy_level": "private"},
        follow_redirects=True,
    )
    client.get("/logout", follow_redirects=True)

    client.post(
        "/register",
        data={"username": "vikram", "email": "vikram@example.com", "password": "password123"},
        follow_redirects=True,
    )
    client.post(
        "/profile",
        data={"full_name": "Vikram Rao", "home_city": "Pune", "privacy_level": "public"},
        follow_redirects=True,
    )
    client.post("/api/saved", json={"destination_id": 18, "action": "add"})
    client.get("/logout", follow_redirects=True)

    # Log in as asha (already friends with rahul via seed_data)
    client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )

    # Unknown friend returns 404
    assert client.get("/friends/nonexistent_user_xyz").status_code == 404

    # Connected friend rahul profile loads (HTTP 200)
    rahul_res = client.get("/friends/rahul")
    assert rahul_res.status_code == 200
    assert b"rahul" in rahul_res.data
    assert b"Remove Friend" in rahul_res.data

    # Public non-friend vikram reveals saved places
    vikram_res = client.get("/friends/vikram")
    assert vikram_res.status_code == 200
    assert b"Vikram Rao" in vikram_res.data
    assert b"Taj Mahal" in vikram_res.data

    # Private user priya hides details from non-friends
    priya_res = client.get("/friends/priya")
    assert priya_res.status_code == 200
    assert b"Profile details are protected" in priya_res.data
    assert b"Kochi" not in priya_res.data

    # Send -> Cancel outgoing friend request lifecycle
    send_res = client.post(
        "/friends",
        data={"action": "send", "identifier": "vikram"},
        follow_redirects=True,
    )
    assert b"Friend request sent to vikram" in send_res.data
    assert b"Cancel" in send_res.data

    from database.models import User, UserConnection
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker

    eng = create_engine(client.application.config["DATABASE_URL"])
    with sessionmaker(bind=eng)() as db:
        asha_u = db.scalar(select(User).where(User.username == "asha"))
        vikram_u = db.scalar(select(User).where(User.username == "vikram"))
        pending_conn = db.scalar(
            select(UserConnection).where(
                UserConnection.requester_id == asha_u.id,
                UserConnection.addressee_id == vikram_u.id,
                UserConnection.status == "pending",
            )
        )
        assert pending_conn is not None
        conn_id = pending_conn.id

    cancel_res = client.post(
        "/friends",
        data={"action": "cancel", "connection_id": str(conn_id)},
        follow_redirects=True,
    )
    assert b"Friend request cancelled" in cancel_res.data

    # Remove friend rahul -> verify removed
    with sessionmaker(bind=eng)() as db:
        rahul_u = db.scalar(select(User).where(User.username == "rahul"))
        rahul_id = rahul_u.id
    rem_res = client.post(
        "/friends",
        data={"action": "remove", "target_user_id": str(rahul_id)},
        follow_redirects=True,
    )
    assert b"Removed rahul from your travel circle" in rem_res.data


def test_vercel_blob_upload_and_postgres_url_normalization(monkeypatch, client):
    from types import SimpleNamespace
    from database.db_connection import _normalize_database_url
    from database.models import UploadedImage
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker

    # Test Postgres/Supabase URL normalization for pg8000
    norm_url, c_args = _normalize_database_url(
        "postgres://postgres.ref:pw@aws-0-ap-south-1.pooler.supabase.com:6543/postgres?sslmode=require&pgbouncer=true"
    )
    assert norm_url.startswith("postgresql+pg8000://")
    assert "sslmode=" not in norm_url
    assert "pgbouncer=" not in norm_url
    assert "ssl_context" in c_args

    # Test Blob storage upload flow
    monkeypatch.setenv("BLOB_READ_WRITE_TOKEN", "vercel_blob_rw_test_token")
    uploaded_calls = []

    def fake_put_blob(pathname, data, *, access, content_type=None, add_random_suffix=False, **kwargs):
        uploaded_calls.append((pathname, len(data), access, content_type))
        return SimpleNamespace(url="https://destinex-test.public.blob.vercel-storage.com/uploads/sample.png")

    import vercel.blob.sync as vercel_blob_sync
    monkeypatch.setattr(vercel_blob_sync, "put_blob", fake_put_blob)

    client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )
    up = client.post(
        "/upload",
        data={"photo": (_make_sample_png_bytes((40, 140, 200)), "blob_test.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert up.status_code == 302
    assert len(uploaded_calls) == 1
    assert uploaded_calls[0][2] == "public"

    eng = create_engine(client.application.config["DATABASE_URL"])
    with sessionmaker(bind=eng)() as db:
        last_img = db.scalars(select(UploadedImage).order_by(UploadedImage.id.desc())).first()
        assert last_img is not None
        assert last_img.file_path == "https://destinex-test.public.blob.vercel-storage.com/uploads/sample.png"


def test_ui_contrast_headings_chatbot_auth_and_mobile_tap_targets():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    style_css = (root / "static" / "css" / "style.css").read_text(encoding="utf-8")
    journey_css = (root / "static" / "css" / "journey.css").read_text(encoding="utf-8")
    chatbot_css = (root / "static" / "css" / "chatbot.css").read_text(encoding="utf-8")
    chatbot_js = (root / "static" / "js" / "chatbot.js").read_text(encoding="utf-8")
    dashboard_html = (root / "templates" / "dashboard.html").read_text(encoding="utf-8")

    # Contrast & accessibility tokens
    assert "--ink-muted: #435565;" in style_css
    assert "--veg: #166534;" in style_css
    # Mobile tap targets >= 44px
    assert "min-width: 44px;" in style_css and "min-height: 44px;" in style_css
    assert "min-width: 44px;" in chatbot_css and "min-height: 44px;" in chatbot_css
    assert "width: 44px;" in journey_css and "height: 44px;" in journey_css
    # Dashboard headings not trapped in reveal-on-scroll
    assert '<section class="section-block reveal-on-scroll">' not in dashboard_html
    assert ".saas-head.reveal-on-scroll" in journey_css
    # Chatbot auto-minimizes on auth pages
    assert "isAuthPage" in chatbot_js
    assert "closePanel()" in chatbot_js


def test_regression_palolem_and_kodandarama_geocoding_and_retry(monkeypatch, client):
    from database.models import UploadedImage
    from modules.geolocation import validate_coordinates
    from modules.place_enrichment import _NON_HOTEL_RE, _is_visitable_attraction
    import modules.ai_recognition as ai_rec
    from sqlalchemy import create_engine, select
    from sqlalchemy.orm import sessionmaker

    assert validate_coordinates(15.0093, 74.0242) == (15.0093, 74.0242)
    assert validate_coordinates(0.0, 0.0) is None
    assert validate_coordinates(95.0, 74.0) is None
    assert validate_coordinates(15.0, 190.0) is None
    assert validate_coordinates("bad", 74.0) is None
    assert _NON_HOTEL_RE.search("Tiffin Hotel")
    assert _NON_HOTEL_RE.search("Boys Hostel")
    assert not _is_visitable_attraction("Konkuduru", "Konkuduru is a village in Kakinada district.", "")
    assert _is_visitable_attraction("Kodandarama Temple", "Kodandarama Temple is a Hindu temple in Gollala Mamidada.", "")

    client.post(
        "/login",
        data={"identifier": "asha@travel.local", "password": "travel123"},
        follow_redirects=True,
    )

    # Case 1: Palolem Beach, Goa (no EXIF, outside 50-place DB)
    monkeypatch.setattr(
        ai_rec,
        "_recognize_worldwide_with_gemini",
        lambda *a, **kw: (
            {
                "identified": True,
                "uncertain": False,
                "landmark_name": "Palolem Beach",
                "city": "Canacona",
                "district": "South Goa",
                "state": "Goa",
                "country": "India",
                "is_india": True,
                "confidence": 0.90,
            },
            "Gemini (gemini-2.5-flash)",
            None,
        ),
    )
    monkeypatch.setattr(
        ai_rec,
        "_verify_place_online",
        lambda *a, **kw: {
            "verified": True,
            "verification_status": "VERIFIED",
            "coordinate_precision": "exact",
            "geo": {"lat": 15.0093, "lon": 74.0242, "city": "Canacona", "district": "Kushavati", "state": "Goa", "country": "India"},
            "wiki_title": "Palolem Beach",
            "wiki_url": "https://en.wikipedia.org/wiki/Palolem_Beach",
            "wiki_extract": "Palolem Beach is in Canacona in Goa, India.",
            "wikidata_url": "",
            "wikivoyage_url": "",
            "thumb": "",
        },
    )
    monkeypatch.setattr(
        ai_rec,
        "enrich_location_bundle",
        lambda *a, **kw: {
            "attractions": [
                {
                    "name": "Butterfly Beach",
                    "category": "Natural Attraction",
                    "description": "Scenic cove near Palolem.",
                    "distance_km": 2.4,
                    "latitude": 15.025,
                    "longitude": 74.011,
                    "image_url": "",
                    "source": "Wikipedia",
                }
            ],
            "hotels": [
                {
                    "name": "Palolem Beach Resort",
                    "category": "Resort",
                    "stars": None,
                    "rating": None,
                    "rating_scale": None,
                    "review_count": None,
                    "rating_source": None,
                    "review_summary": None,
                    "address": "Canacona, Goa",
                    "distance_km": 0.5,
                    "distance_note": "straight-line",
                    "amenities": ["Wi-Fi"],
                    "website": "",
                    "phone": "",
                    "price_tier": None,
                    "image_url": "",
                    "image_credit": "",
                    "lat": 15.011,
                    "lon": 74.023,
                    "source": "OpenStreetMap",
                }
            ],
            "transport": {
                "is_island": False,
                "categories": [
                    {
                        "key": "rail",
                        "heading": "Nearby Railway Stations",
                        "items": [{"name": "Canacona Station", "lat": 15.002, "lon": 74.041, "distance_km": 2.1, "category": "Railway Station", "address": "Canacona"}],
                    }
                ],
            },
            "status": {"attractions": "ok", "hotels": "ok", "transport": "ok"},
        },
    )

    p_up = client.post(
        "/upload",
        data={"photo": (_make_sample_png_bytes((20, 110, 180)), "palolem.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert p_up.status_code == 302
    p_page = client.get(p_up.headers["Location"])
    assert p_page.status_code == 200
    assert b"Palolem Beach" in p_page.data
    assert b"15.0093, 74.0242" in p_page.data
    assert b"Butterfly Beach" in p_page.data
    assert b"Palolem Beach Resort" in p_page.data
    assert b"Canacona Station" in p_page.data
    assert b"Exact Coords" in p_page.data

    # Case 2: Kodandarama Temple -> first INFO_ONLY (coords missing, must NOT say Online Geo Verified!),
    # then retry-enrichment resolves coordinates & nearby spots WITHOUT re-running Gemini!
    gemini_calls = {"n": 0}

    def _kod_gemini(*a, **kw):
        gemini_calls["n"] += 1
        return (
            {
                "identified": True,
                "uncertain": False,
                "landmark_name": "Kodandarama Temple",
                "city": "Gollala Mamidada",
                "district": "Kakinada",
                "state": "Andhra Pradesh",
                "country": "India",
                "is_india": True,
                "confidence": 0.98,
            },
            "Gemini (gemini-2.5-flash)",
            None,
        )

    verify_phase = {"step": 1}

    def _kod_verify(*a, **kw):
        if verify_phase["step"] == 1:
            return {
                "verified": False,
                "verification_status": "INFO_ONLY",
                "coordinate_precision": "none",
                "geo": None,
                "wiki_title": "Kodandarama Temple, Gollala Mamidada",
                "wiki_url": "https://en.wikipedia.org/wiki/Kodandarama_Temple,_Gollala_Mamidada",
                "wiki_extract": "Kodandarama Temple is a Hindu temple located in Gollala Mamidada.",
                "wikidata_url": "",
                "wikivoyage_url": "",
                "thumb": "",
            }
        return {
            "verified": True,
            "verification_status": "VERIFIED",
            "coordinate_precision": "exact",
            "geo": {"lat": 16.938222, "lon": 82.073778, "city": "Gollala Mamidada", "district": "Kakinada", "state": "Andhra Pradesh", "country": "India"},
            "wiki_title": "Kodandarama Temple, Gollala Mamidada",
            "wiki_url": "https://en.wikipedia.org/wiki/Kodandarama_Temple,_Gollala_Mamidada",
            "wiki_extract": "Kodandarama Temple is a Hindu temple located in Gollala Mamidada.",
            "wikidata_url": "",
            "wikivoyage_url": "",
            "thumb": "",
        }

    monkeypatch.setattr(ai_rec, "_recognize_worldwide_with_gemini", _kod_gemini)
    monkeypatch.setattr(ai_rec, "_verify_place_online", _kod_verify)
    monkeypatch.setattr("app._verify_place_online", _kod_verify)
    monkeypatch.setattr(
        "app.enrich_location_bundle",
        lambda *a, **kw: {
            "attractions": [{"name": "Biccavolu", "category": "Historical Monument", "description": "Eastern Chalukya temples.", "distance_km": 9.1, "latitude": 16.96, "longitude": 82.05, "image_url": "", "source": "Wikipedia"}],
            "hotels": [{"name": "Venky Residency", "category": "Hotel", "address": "Kakinada", "distance_km": 11.2, "distance_note": "straight-line", "amenities": [], "website": "", "phone": "", "image_url": "", "lat": 16.95, "lon": 82.12, "source": "OpenStreetMap"}],
            "transport": {"is_island": False, "categories": [{"key": "rail", "heading": "Nearby Railway Stations", "items": [{"name": "Anaparti Railway Station", "lat": 16.94, "lon": 81.95, "distance_km": 12.6, "category": "Railway Station", "address": "Anaparti"}]}]},
            "status": {"attractions": "ok", "hotels": "ok", "transport": "ok"},
        },
    )

    k_up = client.post(
        "/upload",
        data={"photo": (_make_sample_png_bytes((150, 90, 60)), "kodandarama.png")},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    k_loc = k_up.headers["Location"]
    k_id = int(k_loc.rstrip("/").split("/")[-1])
    k_page1 = client.get(k_loc)
    assert k_page1.status_code == 200
    assert b"Online Geo Verified" not in k_page1.data
    assert b"Geo Coordinates" in k_page1.data and b"Unavailable" in k_page1.data
    assert b"Retry Location" in k_page1.data
    assert gemini_calls["n"] == 1

    # Now retry enrichment -> resolves coordinates WITHOUT calling Gemini again
    verify_phase["step"] = 2
    retry_res = client.post(f"/recommendations/{k_id}/retry-enrichment", follow_redirects=True)
    assert retry_res.status_code == 200
    assert gemini_calls["n"] == 1
    assert b"16.9382, 82.0738" in retry_res.data
    assert b"Biccavolu" in retry_res.data
    assert b"Venky Residency" in retry_res.data
    assert b"Exact Coords" in retry_res.data

    # Missing file path rescues cleanly when DB thumbnail fallback exists,
    # while legacy missing upload path (without thumbnail_data) shows explicit placeholder + re-upload button
    eng = create_engine(client.application.config["DATABASE_URL"])
    with sessionmaker(bind=eng)() as db:
        up_row = db.scalars(select(UploadedImage).order_by(UploadedImage.id.desc())).first()
        up_row.file_path = "/static/uploads/missing_ephemeral_file.jpg"
        db.commit()
    rescued_page = client.get(k_loc)
    assert rescued_page.status_code == 200
    assert b"/photo" in rescued_page.data

    with sessionmaker(bind=eng)() as db:
        up_row = db.scalars(select(UploadedImage).order_by(UploadedImage.id.desc())).first()
        up_row.thumbnail_data = None
        db.commit()
    broken_page = client.get(k_loc)
    assert broken_page.status_code == 200
    assert b"Original uploaded photo is unavailable" in broken_page.data
    assert b"Re-upload Photo" in broken_page.data


def test_50_image_verification_suite(tmp_path):
    from tests.run_50_image_suite import run_50_image_suite

    results = run_50_image_suite(tmp_path)
    assert len(results) == 50
    failed = [r for r in results if not r["passed"]]
    assert not failed, f"Failed cases in 50-image suite: {failed}"
