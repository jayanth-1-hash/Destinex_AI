# Location Analysis & Geocoding Pipeline

## 1. End-to-End Orchestration Sequence

1. **Image Ingestion & Validation (`modules/image_processing.py`):**
   - Validates extension (`JPG`, `PNG`, `WEBP`), max size (`10 MB`), Pillow structural integrity (`probe.verify()`), and minimum dimensions (`>= 32x32`).
   - Extracts EXIF GPS coordinates (`extract_exif_gps_from_image`) prior to EXIF orientation normalization (`ImageOps.exif_transpose`).
   - Uploads normalized image bytes to **Vercel Blob** (`modules/cloud_storage.py`) when `BLOB_READ_WRITE_TOKEN` is configured, writing only an ephemeral `/tmp` scratch file deleted immediately after AI inference in `app.py` (`try ... finally`).
2. **Visual Recognition (`modules/ai_recognition.py`):**
   - `_recognize_worldwide_with_gemini` analyzes the image independently worldwide (ignoring catalog boundaries) and outputs landmark name, alternative names, locality/city/district/state/country, visual confidence, candidates, and GPS consistency.
3. **Coordinate Validation & Progressive Geocoding (`modules/geolocation.py`, `modules/ai_recognition.py`):**
   - `validate_coordinates(lat, lon)` rejects non-finite values, booleans, out-of-range latitude/longitude, and `(0.0, 0.0)`.
   - `_verify_place_online` executes a multi-stage verification cascade:
     1. **Primary parallel lookup:** OpenStreetMap Nominatim (`landmark, locality, state, country`), Wikipedia search + REST summary (`extract` + `coordinates`) + MediaWiki `prop=coordinates`, Wikidata (`wbsearchentities` + `wbgetentities` `P625`), Wikivoyage, Wikimedia thumbnail.
     2. **Landmark fallbacks (`coordinate_precision = "exact"`):** Wikipedia `coordinates`, Wikidata `P625`, Nominatim/Photon with district/country and Gemini `alternative_names`, Photon query.
     3. **Locality fallback (`coordinate_precision = "locality"`):** Administrative queries (`city, district, state, country` -> `city, state, country` -> `district, state, country`).
4. **Honest Verification & Confidence Separation:**
   - Visual AI confidence is never presented as database match confidence or proof of coordinates.
   - `verification_status` is strictly separated:
     - `VERIFIED`: Validated landmark-level coordinates exist (`coordinate_precision == "exact"`).
     - `LOCALITY_VERIFIED`: Validated administrative locality coordinates exist (`coordinate_precision == "locality"`).
     - `INFO_ONLY`: Authoritative Wikipedia/Wikidata summary found, coordinates unavailable (`latitude/longitude = None`).
     - `UNVERIFIED`: No coordinates or authoritative summary confirmed.
5. **Concurrent Nearby Enrichment (`modules/place_enrichment.py`):**
   - `enrich_location_bundle` runs attractions, hotels, and categorized transit concurrently with `validate_coordinates()` gating and returns per-category `status` (`ok`, `empty`, `unavailable`, `no_coords`):
     - **Attractions:** Wikipedia `geosearch` (`10 km`) filtered against non-tourism/village stubs + Wikidata SPARQL (`35 km`) + Photon `tourism:attraction` (`28 km`) fallbacks.
     - **Hotels:** Wikidata + bounded Nominatim (`9 km`, `24 km`, `42 km`) + Photon (`30 km`), strictly filtered to `hotel`, `resort`, `guest_house`, `motel` and excluding tiffin/mess/hostel dormitories.
     - **Transportation:** Concurrent Wikidata + Nominatim + Photon queries across bus/taxi (`10–22 km`), metro (`12 km`), rail (`20–50 km`), ferry (`18 km`), and airports (`85–100 km`).
6. **Database Persistence & Targeted Retry (`app.py`, `database/models.py`):**
   - Recognition & enrichment payloads persist in `image_analysis` and `analysis_metadata` (`AnalysisMetadata` table).
   - `POST /recommendations/<analysis_id>/retry-enrichment` retries missing geocoding and/or nearby POI lookups without repeating Gemini Vision inference.
