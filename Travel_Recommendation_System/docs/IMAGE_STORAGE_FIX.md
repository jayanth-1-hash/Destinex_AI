# Uploaded Image Storage & Recovery Fix

## 1. Problem Overview

Previously, uploaded photos were written to `Config.UPLOAD_FOLDER` (`static/uploads` locally, `/tmp/destinex_ai/uploads` on Vercel) and stored as relative URLs (`/static/uploads/<uuid>.<ext>`). In Vercel's stateless serverless runtime, subsequent requests (or refreshes after cold starts/redeployments) frequently route to containers without the original `/tmp` file, causing HTTP 404 responses and broken `"Uploaded landmark photo"` icons in `/recommendations/<id>` and `/dashboard`.

Additionally, `initImageFallbacks()` in `static/js/script.js` only listened for `error` events registered on `DOMContentLoaded`. Because `script.js` uses `defer`, fast-failing 404 `<img>` requests often completed before `DOMContentLoaded`, leaving native broken-image icons unreplaced.

## 2. Architecture Changes

1. **Permanent Cloud Object Storage (`modules/cloud_storage.py`, `modules/image_processing.py`):**
   - Attached Vercel Blob store `destinex-uploads-blob` (`store_D5Qkrrsyg6EuVWuK`) to the Vercel project (`BLOB_READ_WRITE_TOKEN`).
   - `_finalize_image_bytes` encodes normalized (`RGB`, EXIF-transposed, `<= 1280px`) bytes in memory and calls `upload_image_bytes()` (`vercel.blob.sync.put_blob(..., access="public", add_random_suffix=True)`), saving the persistent `https://...public.blob.vercel-storage.com/...` URL into `UploadedImage.file_path`.
   - When `BLOB_READ_WRITE_TOKEN` is active, AI vision inference reads a temporary scratch file in `tempfile.gettempdir()/destinex_scratch` that is removed in a `finally` block in `app.py` immediately after `identify_destination()` returns.
   - Local development and pytest without `BLOB_READ_WRITE_TOKEN` retain local `upload_folder` storage cleanly.

2. **Legacy Record Recovery & Graceful Unavailable UI (`modules/cloud_storage.py`, `app.py`, `templates/recommendations.html`, `templates/dashboard.html`):**
   - `resolve_or_recover_upload_path()` inspects `UploadedImage.file_path` when rendering `/recommendations/<id>` and `/dashboard`:
     - `http://` / `https://` URLs pass straight through.
     - Legacy `/static/uploads/<filename>` records are checked on local disk (and automatically migrated to Vercel Blob if `BLOB_READ_WRITE_TOKEN` is enabled) and searched in Vercel Blob via `query_blobs(prefix="uploads/<stem>")`.
     - If an ephemeral legacy file cannot be recovered, `upload_photo_unavailable=True` is passed to the template so the UI renders an explicit `.img-placeholder` (`"Original uploaded photo is unavailable in cloud storage."`) with a **Re-upload Photo** link instead of a broken icon or unrelated substitute image.

3. **Client-Side Loading & Pre-`DOMContentLoaded` Fallback (`static/js/script.js`, `static/css/journey.css`):**
   - `initImageFallbacks()` now handles both `error` / `load` listeners and already-completed broken images (`img.complete && img.naturalWidth === 0`), clearing `.is-img-loading` shimmer and displaying the re-upload prompt for `[data-uploaded-photo="true"]`.
