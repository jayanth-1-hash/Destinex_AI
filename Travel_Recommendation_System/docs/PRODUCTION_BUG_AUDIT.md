# Production Bug Audit — Destinex AI

## 1. Executive Summary

Investigation of live screenshots on `https://travelrecommendationsystem.vercel.app/` (`/recommendations/2` for **Palolem Beach, Goa**, and `/recommendations/1` for **Kodandarama Temple, Gollala Mamidada, Andhra Pradesh**) alongside the deployed commit (`c2c9097`) and current codebase identified four compounding production defects:

1. **Broken Uploaded Image Rendering (`Uploaded landmark photo`):**
   - `c2c9097` wrote uploads to `/tmp/destinex_ai/uploads/<hex>.<ext>` and persisted `/static/uploads/<hex>.<ext>` in the database. Across serverless invocations or redeployments, different Lambda instances cannot read another instance's `/tmp` filesystem, causing `404` responses.
   - `initImageFallbacks()` in `static/js/script.js` used `<script defer>` and only attached a `DOMContentLoaded` `error` listener without inspecting images whose `error` already fired prior to `DOMContentLoaded` (`img.complete && img.naturalWidth === 0`), leaving a raw broken-image icon on screen.
2. **Missing Coordinates & False Positive `"Online Geo Verified"` Badge (Kodandarama Temple):**
   - `_geocode_nominatim` in `modules/ai_recognition.py` queried `"Kodandarama Temple, Gollala Mamidada, Andhra Pradesh, India"` and returned `[]` on OpenStreetMap Nominatim.
   - `_fetch_wikipedia_page_info` found the Wikipedia article (`Kodandarama Temple, Gollala Mamidada`) and extracted its summary text, but discarded `summary_resp.json()["coordinates"]` (`16.93822222, 82.07377778`), while `_fetch_wikidata_entity` discarded `P625` coordinates (`Q104867029`).
   - `_verify_place_online` computed `"verified": bool(geo or wiki_url or wd_url)`, setting `verification_status = "VERIFIED"` even when `geo` was `None` and `latitude`/`longitude` were `None`. `templates/recommendations.html` then rendered `✓ Online Geo Verified | Coords` alongside `"No verified coordinates available to plot on the map yet."` and `0 pins` / `0 sights` / `0 hotels` / `0 transit`.
3. **False Hotel Entries & Unfiltered Village Stubs in Nearby Enrichment:**
   - `fetch_enriched_hotels` in `modules/place_enrichment.py` used an overly permissive condition (`row.get("osm_key") in {"tourism", "wikidata"} or row.get("osm_value") in ...`), admitting non-hotel OSM features (e.g., `"Tiffin Hotel"`, `"Boys Hostel"`, `"Temple Street"`).
   - `fetch_enriched_attractions` only queried Wikipedia `geosearch` (`10 km` cap) without filtering out plain administrative village/mandal stubs (`"is a village in ..."`).
   - Failed or coordinate-less API lookups were displayed as `0` instead of clearly distinguishing `unavailable` / `no_coords` and offering a retry action.
4. **Ephemeral Serverless Persistence (Pre-Migration Baseline):**
   - `c2c9097` lacked persistent Postgres (`DATABASE_URL`), DB-backed Flask sessions (`app_sessions`), DB-backed `analysis_metadata`, and DB-backed `user_saved_destinations`.

## 2. Root Cause Matrix

| Symptom Observed | Responsible Component | Verified Root Cause | Permanent Fix |
| --- | --- | --- | --- |
| Broken `"Uploaded landmark photo"` icon | `app.py`, `modules/image_processing.py`, `static/js/script.js` | Ephemeral `/tmp` paths across serverless functions + pre-`DOMContentLoaded` `404` ignored by deferred `initImageFallbacks()` | Vercel Blob (`modules/cloud_storage.py`), `resolve_or_recover_upload_path()`, immediate `naturalWidth === 0` fallback + Re-upload CTA |
| Kodandarama Temple `0 pins`, `0 sights/hotels/transit` | `modules/ai_recognition.py` | Nominatim missed temple name; Wikipedia summary `coordinates` (`16.938222, 82.073778`) & Wikidata `P625` & Photon & locality fallback were not extracted | Multi-stage cascade: Nominatim -> Wikipedia REST/MediaWiki `coordinates` -> Wikidata `P625` -> Photon -> Administrative locality fallback |
| False `✓ Online Geo Verified \| Coords` with missing coords | `modules/ai_recognition.py`, `templates/recommendations.html` | `"verified": bool(geo or wiki_url or wd_url)` treated text-only Wikipedia hit as coordinate verification | Strict `validate_coordinates()`, separate `VERIFIED` / `LOCALITY_VERIFIED` / `INFO_ONLY` / `UNVERIFIED` states |
| Non-hotels & village stubs in nearby results | `modules/place_enrichment.py` | `osm_key == "tourism"` OR condition admitted non-hotels; no village stub filter or regional Wikidata attraction fallback | Strict `tourism` hotel types + `_NON_HOTEL_RE`, `_VILLAGE_OR_ADMIN_RE` filter, Wikidata SPARQL + Photon attraction/hotel/transit fallbacks |
| No recovery when nearby API fails | `app.py`, `templates/recommendations.html` | Zero retry path without re-running Gemini Vision; `0` shown for failed lookups | `POST /recommendations/<id>/retry-enrichment` and per-category `enrichment_status` (`ok` / `empty` / `unavailable` / `no_coords`) |
