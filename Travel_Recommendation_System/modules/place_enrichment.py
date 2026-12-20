"""Supplementary live travel enrichment: authentic attraction images/descriptions, hotels, and categorized transit."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import re
import threading
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from modules.geolocation import haversine_km, validate_coordinates

HTTP_HEADERS = {"User-Agent": "BharatLensTravelResearch/3.1 (enrichment-layer)"}

_SESSION_LOCK = threading.Lock()
_HTTP_SESSION: requests.Session | None = None
_NOMINATIM_LOCK = threading.Lock()
_LAST_NOMINATIM_TS = 0.0
_ENRICH_CACHE: dict[str, tuple[float, Any]] = {}
_CACHE_TTL_SECONDS = 900.0

_BAD_IMAGE_RE = re.compile(
    r"(logo|flag|map|locator|icon|coat_of_arms|seal|emblem|blank|placeholder|diagram|chart|signature|commons-logo)",
    re.IGNORECASE,
)
_EVENT_OR_UNVISITABLE_RE = re.compile(
    r"\b(shipwreck|sinking of|wreck of|capsiz|explosion|sabotage|arson|bombing|massacre|riot|mutiny|"
    r"battle of|siege of|treaty of|assassination|earthquake|hurricane|tornado|flooding|collision|"
    r"election|constituency|demographics|census|zip code|area code|postal code|school district|"
    r"high school|middle school|elementary school|university|college|academy|hospital|clinic|"
    r"private residence|condominium|apartment building|office building|warehouse|supermarket|"
    r"shopping mall|strip mall|parking lot|sewage|wastewater|landfill|power plant|substation)\b",
    re.IGNORECASE,
)
_EXCLUDED_EXTRACT_RE = re.compile(
    r"\b(was an act of|was a battle|was a shipwreck|was a sinking|was a collision|was an explosion|"
    r"was an earthquake|was a hurricane|closed permanently|demolished in|no longer exists|inaccessible to the public|"
    r"restricted military|private property)\b",
    re.IGNORECASE,
)
_ISLAND_HINT_RE = re.compile(r"\b(island|islet|isle|liberty island|ellis island|alcatraz|elephanta|havelock|swaraj dweep)\b", re.IGNORECASE)
_VILLAGE_OR_ADMIN_RE = re.compile(
    r"\b(is a village in|is a small village in|is a census town in|is a mandal in|is a tehsil in|is a taluka in|gram panchayat in)\b",
    re.IGNORECASE,
)
_VISIT_WHITELIST_RE = re.compile(
    r"\b(temple|fort|palace|beach|waterfall|falls|lake|park|sanctuary|wildlife|museum|monument|memorial|cave|caves|dam|garden|church|cathedral|mosque|shrine|monastery|heritage|lighthouse|island|observatory|viewpoint)\b",
    re.IGNORECASE,
)
_NON_HOTEL_RE = re.compile(
    r"\b(tiffin|canteen|mess|boys hostel|girls hostel|ladies hostel|student hostel|dormitory|pg accommodation|temple street|main road)\b",
    re.IGNORECASE,
)


def _get_session() -> requests.Session:
    global _HTTP_SESSION
    with _SESSION_LOCK:
        if _HTTP_SESSION is None:
            sess = requests.Session()
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update(HTTP_HEADERS)
            _HTTP_SESSION = sess
        return _HTTP_SESSION


def _cache_get(key: str) -> tuple[bool, Any]:
    now = time.monotonic()
    with _SESSION_LOCK:
        item = _ENRICH_CACHE.get(key)
        if item and item[0] > now:
            return True, item[1]
    return False, None


def _cache_set(key: str, value: Any) -> None:
    with _SESSION_LOCK:
        if len(_ENRICH_CACHE) > 400:
            _ENRICH_CACHE.clear()
        _ENRICH_CACHE[key] = (time.monotonic() + _CACHE_TTL_SECONDS, value)


def _norm(val: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (val or "").lower()).strip()


def _is_valid_image_url(url: str) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return False
    low = url.lower().split("?")[0]
    if not low.endswith((".jpg", ".jpeg", ".png", ".webp")):
        return False
    return not bool(_BAD_IMAGE_RE.search(low))


def _classify_attraction_category(title: str, extract: str, wd_desc: str = "", osm_val: str = "") -> str:
    text = f"{title} {extract} {wd_desc} {osm_val}".lower()
    if any(k in text for k in ("museum", "gallery", "hall of fame")):
        return "Museum"
    if any(k in text for k in ("memorial", "monument", "statue", "cenotaph")):
        return "Monument / Memorial"
    if any(k in text for k in ("temple", "church", "cathedral", "mosque", "shrine", "monastery", "gurdwara", "synagogue")):
        return "Religious Site"
    if any(k in text for k in ("fort", "castle", "palace", "citadel", "ruins", "heritage", "historic")):
        return "Historical Monument"
    if any(k in text for k in ("state park", "national park", "park", "garden", "botanical")):
        return "Park & Nature"
    if any(k in text for k in ("viewpoint", "observatory", "lighthouse", "promenade", "esplanade", "overlook")):
        return "Viewpoint"
    if any(k in text for k in ("island", "waterfall", "beach", "lake", "valley", "canyon", "cave")):
        return "Natural Attraction"
    if any(k in text for k in ("theater", "theatre", "cultural", "opera", "aquarium", "zoo")):
        return "Cultural Attraction"
    return "Tourist Attraction"


def _is_visitable_attraction(title: str, extract: str, wd_desc: str = "") -> bool:
    combined = f"{title} {wd_desc}".strip()
    if not title or _EVENT_OR_UNVISITABLE_RE.search(combined):
        return False
    if extract and _EXCLUDED_EXTRACT_RE.search(extract):
        return False
    low_title = title.lower()
    if any(bad in low_title for bad in ("list of ", "index of ", "category:", "disambiguation")):
        return False
    # Exclude pure rivers/bays/channels or plain administrative villages unless tourism-related
    low_wd = (wd_desc or "").lower()
    if any(geo in low_wd for geo in ("river in", "strait in", "channel in", "neighborhood in", "borough of")) and not any(
        ok in low_title for ok in ("park", "island", "bridge", "pier", "promenade", "waterfront", "beach")
    ):
        return False
    if extract and _VILLAGE_OR_ADMIN_RE.search(extract) and not _VISIT_WHITELIST_RE.search(f"{title} {extract}"):
        return False
    if "village in" in low_wd and not _VISIT_WHITELIST_RE.search(f"{title} {extract}"):
        return False
    return True


def _truncate_sentence(text: str, max_chars: int = 210) -> str:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
    return clipped + "..."


def _fetch_wikidata_batch(qids: list[str], timeout_s: float = 3.5) -> dict[str, dict[str, str]]:
    clean_ids = [q for q in qids if q and q.startswith("Q")]
    if not clean_ids:
        return {}
    key = f"wdbatch:{','.join(sorted(clean_ids))}"
    hit, cached = _cache_get(key)
    if hit:
        return cached
    out: dict[str, dict[str, str]] = {}
    try:
        r = _get_session().get(
            "https://www.wikidata.org/w/api.php",
            params={"action": "wbgetentities", "ids": "|".join(clean_ids[:25]), "props": "descriptions|claims", "languages": "en", "format": "json"},
            timeout=timeout_s,
        )
        if r.status_code == 200:
            entities = r.json().get("entities") or {}
            for qid, ent in entities.items():
                desc = str(((ent.get("descriptions") or {}).get("en") or {}).get("value") or "").strip()
                claims = ent.get("claims") or {}
                # P856 = official website, P18 = image filename
                website = ""
                for cl in claims.get("P856") or []:
                    val = ((cl.get("mainsnak") or {}).get("datavalue") or {}).get("value")
                    if isinstance(val, str) and val.startswith(("http://", "https://")):
                        website = val
                        break
                p18_img = ""
                for cl in claims.get("P18") or []:
                    val = ((cl.get("mainsnak") or {}).get("datavalue") or {}).get("value")
                    if isinstance(val, str) and not _BAD_IMAGE_RE.search(val):
                        fn = requests.utils.quote(val.replace(" ", "_"))
                        p18_img = f"https://commons.wikimedia.org/wiki/Special:FilePath/{fn}?width=640"
                        break
                out[qid] = {"desc": desc, "website": website, "p18_img": p18_img}
    except Exception:
        out = {}
    if out:
        _cache_set(key, out)
    return out


def _fetch_attractions_with_status(
    place_name: str,
    lat: float,
    lon: float,
    limit: int = 6,
) -> tuple[list[dict[str, Any]], str]:
    """Discover genuine nearby visitable attractions and report retrieval status."""
    valid = validate_coordinates(lat, lon)
    if not valid:
        return [], "no_coords"
    lat, lon = valid

    cache_key = f"attr_v2:{lat:.3f},{lon:.3f}:{_norm(place_name)}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached, ("ok" if cached else "empty")

    self_norm = _norm(place_name)
    candidates: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    wiki_failed = False

    def _query_wiki_batch(radius_m: int) -> tuple[dict[str, Any], bool]:
        try:
            r = _get_session().get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "geosearch",
                    "ggscoord": f"{lat}|{lon}",
                    "ggsradius": min(10000, radius_m),
                    "ggslimit": 20,
                    "prop": "pageimages|extracts|pageprops|coordinates|info",
                    "inprop": "url",
                    "piprop": "thumbnail",
                    "pithumbsize": 640,
                    "exsentences": 2,
                    "exintro": 1,
                    "explaintext": 1,
                    "format": "json",
                },
                timeout=5.5,
            )
            if r.status_code == 200:
                return ((r.json().get("query") or {}).get("pages") or {}), False
            return {}, True
        except Exception:
            return {}, True

    pages, wiki_failed = _query_wiki_batch(10000)
    if wiki_failed:
        pages, wiki_failed = _query_wiki_batch(10000)

    qids = [
        str((p.get("pageprops") or {}).get("wikibase_item") or "")
        for p in pages.values()
        if (p.get("pageprops") or {}).get("wikibase_item")
    ]
    wd_map = _fetch_wikidata_batch(qids, timeout_s=3.5)

    for page in pages.values():
        title = str(page.get("title") or "").strip()
        t_norm = _norm(title)
        if not title or not t_norm:
            continue
        if self_norm and (self_norm == t_norm or self_norm in t_norm or t_norm in self_norm):
            continue
        coords_list = page.get("coordinates") or []
        if not coords_list:
            continue
        p_coords = validate_coordinates(coords_list[0].get("lat"), coords_list[0].get("lon"))
        if not p_coords:
            continue
        p_lat, p_lon = p_coords
        dist = haversine_km(lat, lon, p_lat, p_lon)
        if dist < 0.08:
            continue

        extract = str(page.get("extract") or "").strip()
        qid = str((page.get("pageprops") or {}).get("wikibase_item") or "")
        wd = wd_map.get(qid, {})
        wd_desc = wd.get("desc", "")
        if not _is_visitable_attraction(title, extract, wd_desc):
            continue

        if t_norm in seen_norms or any(haversine_km(p_lat, p_lon, c["latitude"], c["longitude"]) < 0.12 for c in candidates):
            continue

        thumb = str((page.get("thumbnail") or {}).get("source") or "").strip()
        img_url = thumb if _is_valid_image_url(thumb) else (wd.get("p18_img") or "")
        img_credit = "Wikimedia Commons / Wikipedia" if img_url else ""

        seen_norms.add(t_norm)
        candidates.append(
            {
                "name": title,
                "category": _classify_attraction_category(title, extract, wd_desc),
                "description": _truncate_sentence(extract or wd_desc or f"Verified landmark near {place_name}."),
                "distance_km": round(dist, 1),
                "latitude": p_lat,
                "longitude": p_lon,
                "image_url": img_url,
                "image_credit": img_credit,
                "official_url": wd.get("website") or str(page.get("fullurl") or ""),
                "wiki_url": str(page.get("fullurl") or ""),
                "rating": None,
                "review_count": None,
                "opening_hours": None,
                "entry_fee": None,
                "source": "Wikipedia & Wikimedia Commons",
            }
        )

    # Expand to regional Wikidata/Photon sights within 35 km when local Wikipedia < 3
    extra_failed = False
    if len(candidates) < 3:
        wd_sights, wd_err = _fetch_wikidata_attractions(lat, lon, radius_km=35)
        extra_failed = wd_err
        for item in wd_sights:
            t_norm = _norm(item["name"])
            if not t_norm or t_norm in seen_norms or (self_norm and (self_norm in t_norm or t_norm in self_norm)):
                continue
            if item["distance_km"] < 0.08:
                continue
            if any(haversine_km(item["latitude"], item["longitude"], c["latitude"], c["longitude"]) < 0.12 for c in candidates):
                continue
            seen_norms.add(t_norm)
            candidates.append(item)

        if len(candidates) < 3:
            ph_attr, ph_err = _photon_poi_query("attraction", lat, lon, max_km=28.0, osm_tag="tourism:attraction", limit=8)
            extra_failed = extra_failed and ph_err
            for row in ph_attr:
                t_norm = _norm(row["name"])
                if not t_norm or t_norm in seen_norms or (self_norm and (self_norm in t_norm or t_norm in self_norm)):
                    continue
                if row["distance_km"] < 0.08 or not _is_visitable_attraction(row["name"], "", ""):
                    continue
                if any(haversine_km(row["lat"], row["lon"], c["latitude"], c["longitude"]) < 0.12 for c in candidates):
                    continue
                seen_norms.add(t_norm)
                addr_or_dist = row["address"] or f"{row['distance_km']} km away"
                candidates.append(
                    {
                        "name": row["name"],
                        "category": _classify_attraction_category(row["name"], "", "", row.get("osm_value") or ""),
                        "description": f"Verified landmark near {place_name} ({addr_or_dist}).",
                        "distance_km": row["distance_km"],
                        "latitude": row["lat"],
                        "longitude": row["lon"],
                        "image_url": "",
                        "image_credit": "",
                        "official_url": "",
                        "wiki_url": "",
                        "rating": None,
                        "review_count": None,
                        "opening_hours": None,
                        "entry_fee": None,
                        "source": "OpenStreetMap Photon",
                    }
                )

    candidates.sort(key=lambda c: (0 if c["image_url"] else 1, c["distance_km"]))
    result = candidates[:limit]
    if result:
        _cache_set(cache_key, result)
        return result, "ok"
    if wiki_failed or extra_failed:
        return [], "unavailable"
    _cache_set(cache_key, [])
    return [], "empty"


def _fetch_wikidata_attractions(lat: float, lon: float, radius_km: int = 35) -> tuple[list[dict[str, Any]], bool]:
    """Fetch regional tourist attractions/temples/monuments/parks from Wikidata SPARQL."""
    headers = {**HTTP_HEADERS, "Accept": "application/sparql-results+json"}
    query = f"""
SELECT DISTINCT ?item ?itemLabel ?itemDescription ?coord ?image ?website WHERE {{
  SERVICE wikibase:around {{
    ?item wdt:P625 ?coord .
    bd:serviceParam wikibase:center "Point({lon} {lat})"^^geo:wktLiteral .
    bd:serviceParam wikibase:radius "{radius_km}" .
  }}
  VALUES ?type {{ wd:Q570116 wd:Q839954 wd:Q44613 wd:Q33506 wd:Q22698 wd:Q23413 wd:Q34038 wd:Q40080 wd:Q811979 }}
  ?item wdt:P31 ?type .
  OPTIONAL {{ ?item wdt:P18 ?image . }}
  OPTIONAL {{ ?item wdt:P856 ?website . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}} LIMIT 24
"""
    items: list[dict[str, Any]] = []
    failed = False
    try:
        r = _get_session().get(
            "https://query.wikidata.org/sparql",
            params={"query": query, "format": "json"},
            headers=headers,
            timeout=5.5,
        )
        if r.status_code != 200:
            return [], True
        for b in (r.json().get("results") or {}).get("bindings") or []:
            lbl = str((b.get("itemLabel") or {}).get("value") or "").strip()
            if not lbl or (lbl.startswith("Q") and lbl[1:].isdigit()):
                continue
            desc = str((b.get("itemDescription") or {}).get("value") or "").strip()
            if not _is_visitable_attraction(lbl, "", desc):
                continue
            p_lat, p_lon = _parse_wkt_point(str((b.get("coord") or {}).get("value") or ""))
            p_coords = validate_coordinates(p_lat, p_lon)
            if not p_coords:
                continue
            dist = haversine_km(lat, lon, p_coords[0], p_coords[1])
            img = _normalize_commons_url(str((b.get("image") or {}).get("value") or ""))
            if img and not _is_valid_image_url(img):
                img = ""
            web = str((b.get("website") or {}).get("value") or "").strip()
            items.append(
                {
                    "name": lbl,
                    "category": _classify_attraction_category(lbl, "", desc),
                    "description": _truncate_sentence(desc or f"Regional landmark ({round(dist, 1)} km away)."),
                    "distance_km": round(dist, 1),
                    "latitude": p_coords[0],
                    "longitude": p_coords[1],
                    "image_url": img,
                    "image_credit": "Wikimedia Commons" if img else "",
                    "official_url": web if web.startswith(("http://", "https://")) else "",
                    "wiki_url": str((b.get("item") or {}).get("value") or ""),
                    "rating": None,
                    "review_count": None,
                    "opening_hours": None,
                    "entry_fee": None,
                    "source": "Wikidata",
                }
            )
    except Exception:
        failed = True
    items.sort(key=lambda x: x["distance_km"])
    return items, failed


def _photon_poi_query(
    query: str,
    lat: float,
    lon: float,
    max_km: float,
    osm_tag: str | None = None,
    limit: int = 8,
    timeout_s: float = 4.0,
) -> tuple[list[dict[str, Any]], bool]:
    """Query Komoot Photon API around (lat, lon) with distance filtering."""
    params: dict[str, Any] = {"q": query, "lat": lat, "lon": lon, "limit": limit}
    if osm_tag:
        params["osm_tag"] = osm_tag
    items: list[dict[str, Any]] = []
    try:
        r = _get_session().get("https://photon.komoot.io/api/", params=params, timeout=timeout_s)
        if r.status_code != 200:
            return [], True
        for feat in r.json().get("features") or []:
            props = feat.get("properties") or {}
            coords = (feat.get("geometry") or {}).get("coordinates") or []
            if len(coords) < 2:
                continue
            valid = validate_coordinates(coords[1], coords[0])
            if not valid:
                continue
            p_name = str(props.get("name") or "").strip()
            if not p_name:
                continue
            dist = haversine_km(lat, lon, valid[0], valid[1])
            if dist > max_km:
                continue
            addr_parts = [
                props.get("housenumber"),
                props.get("street"),
                props.get("district"),
                props.get("city") or props.get("town") or props.get("village"),
                props.get("state"),
            ]
            items.append(
                {
                    "name": p_name,
                    "lat": valid[0],
                    "lon": valid[1],
                    "distance_km": round(dist, 1),
                    "address": ", ".join(str(x).strip() for x in addr_parts if x and str(x).strip()),
                    "city": str(props.get("city") or props.get("town") or props.get("state") or "").strip(),
                    "osm_key": str(props.get("osm_key") or ""),
                    "osm_value": str(props.get("osm_value") or ""),
                    "extratags": {},
                }
            )
    except Exception:
        return [], True
    items.sort(key=lambda x: x["distance_km"])
    return items, False


def fetch_enriched_attractions(
    place_name: str,
    lat: float,
    lon: float,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Discover genuine nearby visitable attractions with authentic images, descriptions, and categories."""
    items, _ = _fetch_attractions_with_status(place_name, lat, lon, limit=limit)
    return items


def _parse_wkt_point(wkt: str) -> tuple[float | None, float | None]:
    m = re.search(r"Point\(\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*\)", wkt or "")
    if not m:
        return None, None
    return float(m.group(2)), float(m.group(1))


def _normalize_commons_url(url: str) -> str:
    if not url:
        return ""
    clean = url.strip()
    if clean.startswith("http://"):
        clean = "https://" + clean[len("http://"):]
    if "commons.wikimedia.org/wiki/Special:FilePath/" in clean and "width=" not in clean:
        sep = "&" if "?" in clean else "?"
        clean = f"{clean}{sep}width=640"
    return clean


def _wikidata_poi_fetch(lat: float, lon: float) -> dict[str, list[dict[str, Any]]]:
    """Fetch nearby hotels, rail/metro/bus/ferry stations, and airports from Wikidata SPARQL (cached 15m)."""
    cache_key = f"wdpoi:{lat:.3f},{lon:.3f}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached

    buckets: dict[str, list[dict[str, Any]]] = {
        "hotel": [],
        "rail": [],
        "metro": [],
        "bus": [],
        "ferry": [],
        "air": [],
    }
    headers = {**HTTP_HEADERS, "Accept": "application/sparql-results+json"}

    q_local = f"""
SELECT DISTINCT ?item ?itemLabel ?type ?coord ?image ?website ?street WHERE {{
  SERVICE wikibase:around {{
    ?item wdt:P625 ?coord .
    bd:serviceParam wikibase:center "Point({lon} {lat})"^^geo:wktLiteral .
    bd:serviceParam wikibase:radius "15" .
  }}
  VALUES ?type {{ wd:Q27686 wd:Q55488 wd:Q928830 wd:Q2175765 wd:Q494829 wd:Q953806 wd:Q1478783 wd:Q44782 }}
  ?item wdt:P31 ?type .
  OPTIONAL {{ ?item wdt:P18 ?image . }}
  OPTIONAL {{ ?item wdt:P856 ?website . }}
  OPTIONAL {{ ?item wdt:P6375 ?street . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}} LIMIT 70
"""
    q_air = f"""
SELECT DISTINCT ?item ?itemLabel ?type ?coord ?image ?website ?iata WHERE {{
  SERVICE wikibase:around {{
    ?item wdt:P625 ?coord .
    bd:serviceParam wikibase:center "Point({lon} {lat})"^^geo:wktLiteral .
    bd:serviceParam wikibase:radius "85" .
  }}
  VALUES ?type {{ wd:Q1248784 wd:Q644371 wd:Q94993988 }}
  ?item wdt:P31 ?type .
  ?item wdt:P238 ?iata .
  OPTIONAL {{ ?item wdt:P18 ?image . }}
  OPTIONAL {{ ?item wdt:P856 ?website . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}} LIMIT 12
"""
    q_ferry = f"""
SELECT DISTINCT ?item ?itemLabel ?type ?coord ?image ?website WHERE {{
  SERVICE wikibase:around {{
    ?item wdt:P625 ?coord .
    bd:serviceParam wikibase:center "Point({lon} {lat})"^^geo:wktLiteral .
    bd:serviceParam wikibase:radius "20" .
  }}
  VALUES ?type {{ wd:Q1478783 wd:Q44782 }}
  ?item wdt:P31 ?type .
  OPTIONAL {{ ?item wdt:P18 ?image . }}
  OPTIONAL {{ ?item wdt:P856 ?website . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}} LIMIT 12
"""
    type_map = {
        "Q27686": ("hotel", "Hotel"),
        "Q55488": ("rail", "Railway Station"),
        "Q928830": ("metro", "Metro / Subway"),
        "Q2175765": ("metro", "Tram / Light Rail"),
        "Q494829": ("bus", "Bus Station"),
        "Q953806": ("bus", "Bus Stop"),
        "Q1478783": ("ferry", "Ferry Terminal"),
        "Q44782": ("ferry", "Harbor / Ferry Port"),
        "Q1248784": ("air", "Airport"),
        "Q644371": ("air", "International Airport"),
        "Q94993988": ("air", "Domestic Airport"),
    }

    def _run_sparql(query_str: str) -> list[dict[str, Any]]:
        try:
            r = _get_session().get(
                "https://query.wikidata.org/sparql",
                params={"query": query_str, "format": "json"},
                headers=headers,
                timeout=6.0,
            )
            if r.status_code == 200:
                return (r.json().get("results") or {}).get("bindings") or []
        except Exception:
            pass
        return []

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = (
            pool.submit(_run_sparql, q_local).result()
            + pool.submit(_run_sparql, q_air).result()
            + pool.submit(_run_sparql, q_ferry).result()
        )

    for b in rows:
        lbl = str((b.get("itemLabel") or {}).get("value") or "").strip()
        if not lbl or (lbl.startswith("Q") and lbl[1:].isdigit()):
            continue
        qid_type = str((b.get("type") or {}).get("value") or "").rsplit("/", 1)[-1]
        bucket_key, cat_label = type_map.get(qid_type, ("", ""))
        if not bucket_key:
            continue
        p_lat, p_lon = _parse_wkt_point(str((b.get("coord") or {}).get("value") or ""))
        if p_lat is None or p_lon is None:
            continue
        dist = haversine_km(lat, lon, p_lat, p_lon)
        img = _normalize_commons_url(str((b.get("image") or {}).get("value") or ""))
        if img and not _is_valid_image_url(img):
            img = ""
        web = str((b.get("website") or {}).get("value") or "").strip()
        street = str((b.get("street") or {}).get("value") or "").strip()
        iata = str((b.get("iata") or {}).get("value") or "").strip()
        buckets[bucket_key].append(
            {
                "name": lbl,
                "lat": p_lat,
                "lon": p_lon,
                "distance_km": round(dist, 1),
                "address": street,
                "city": "",
                "osm_key": "wikidata",
                "osm_value": cat_label,
                "category": cat_label,
                "image_url": img,
                "image_credit": "Wikimedia Commons" if img else "",
                "website": web if web.startswith(("http://", "https://")) else "",
                "code": iata or None,
                "extratags": {},
            }
        )

    for k in buckets:
        buckets[k].sort(key=lambda x: x["distance_km"])
    if any(buckets.values()):
        _cache_set(cache_key, buckets)
    return buckets


def _nominatim_viewbox_query(
    query: str,
    lat: float,
    lon: float,
    deg_radius: float,
    max_km: float,
    limit: int = 12,
    timeout_s: float = 5.0,
) -> list[dict[str, Any]]:
    """Polite serialized Nominatim bounded-viewbox search with extratags & structured address."""
    global _LAST_NOMINATIM_TS
    cache_key = f"nomvb:{query.lower()}:{lat:.3f},{lon:.3f}:{deg_radius:.2f}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached

    vb = f"{lon - deg_radius:.4f},{lat + deg_radius:.4f},{lon + deg_radius:.4f},{lat - deg_radius:.4f}"
    items: list[dict[str, Any]] = []
    try:
        with _NOMINATIM_LOCK:
            wait = 0.25 - (time.monotonic() - _LAST_NOMINATIM_TS)
            if wait > 0:
                time.sleep(wait)
            r = _get_session().get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": query,
                    "viewbox": vb,
                    "bounded": 1,
                    "format": "jsonv2",
                    "extratags": 1,
                    "addressdetails": 1,
                    "limit": limit,
                },
                timeout=timeout_s,
            )
            _LAST_NOMINATIM_TS = time.monotonic()

        if r.status_code == 200:
            for feat in r.json() or []:
                p_name = str(feat.get("name") or "").strip()
                if not p_name:
                    disp = str(feat.get("display_name") or "").split(",")[0].strip()
                    p_name = disp
                if not p_name:
                    continue
                p_lat = float(feat["lat"])
                p_lon = float(feat["lon"])
                dist = haversine_km(lat, lon, p_lat, p_lon)
                if dist > max_km:
                    continue
                addr = feat.get("address") or {}
                addr_parts = [
                    addr.get("house_number"),
                    addr.get("road"),
                    addr.get("suburb") or addr.get("neighbourhood"),
                    addr.get("city") or addr.get("town") or addr.get("village") or addr.get("county"),
                    addr.get("state"),
                    addr.get("country"),
                ]
                address = ", ".join(str(x).strip() for x in addr_parts if x and str(x).strip())
                items.append(
                    {
                        "name": p_name,
                        "lat": p_lat,
                        "lon": p_lon,
                        "distance_km": round(dist, 1),
                        "address": address,
                        "city": str(addr.get("city") or addr.get("town") or addr.get("state") or "").strip(),
                        "osm_key": str(feat.get("category") or ""),
                        "osm_value": str(feat.get("type") or ""),
                        "extratags": feat.get("extratags") or {},
                    }
                )
    except Exception:
        items = []

    items.sort(key=lambda x: x["distance_km"])
    if items:
        _cache_set(cache_key, items)
    return items


def _fetch_exact_wikipedia_image_for_entity(name: str, lat: float, lon: float) -> tuple[str, str]:
    """Fetch a verified Wikipedia/Wikimedia image ONLY when title and coordinates match the exact property (<0.6 km)."""
    if not name:
        return "", ""
    cache_key = f"exactimg:{_norm(name)}:{lat:.3f},{lon:.3f}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    img_url, credit = "", ""
    try:
        r = _get_session().get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "geosearch",
                "ggscoord": f"{lat}|{lon}",
                "ggsradius": 800,
                "ggslimit": 8,
                "prop": "pageimages|coordinates",
                "piprop": "thumbnail",
                "pithumbsize": 640,
                "format": "json",
            },
            timeout=3.0,
        )
        if r.status_code == 200:
            target_tokens = {t for t in _norm(name).split() if len(t) >= 3}
            pages = (r.json().get("query") or {}).get("pages") or {}
            for page in pages.values():
                p_title = str(page.get("title") or "")
                p_tokens = {t for t in _norm(p_title).split() if len(t) >= 3}
                if not target_tokens or len(target_tokens & p_tokens) < max(1, min(2, len(target_tokens))):
                    continue
                coords = page.get("coordinates") or []
                if coords:
                    d = haversine_km(lat, lon, float(coords[0]["lat"]), float(coords[0]["lon"]))
                    if d > 0.6:
                        continue
                thumb = str((page.get("thumbnail") or {}).get("source") or "")
                if _is_valid_image_url(thumb):
                    img_url = thumb
                    credit = "Wikimedia Commons / Wikipedia"
                    break
    except Exception:
        img_url, credit = "", ""
    _cache_set(cache_key, (img_url, credit))
    return img_url, credit


def _fetch_google_place_hotel_details(name: str, lat: float, lon: float, api_key: str) -> dict[str, Any]:
    """Optional Google Places lookup when GOOGLE_PLACES_API_KEY is configured (verifies name + proximity < 0.4 km)."""
    if not api_key:
        return {}
    cache_key = f"gp:{_norm(name)}:{lat:.3f},{lon:.3f}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached
    details: dict[str, Any] = {}
    try:
        r = _get_session().get(
            "https://maps.googleapis.com/maps/api/place/nearbysearch/json",
            params={"location": f"{lat},{lon}", "radius": 400, "keyword": name, "type": "lodging", "key": api_key},
            timeout=3.5,
        )
        if r.status_code == 200:
            results = r.json().get("results") or []
            for item in results[:3]:
                gloc = (item.get("geometry") or {}).get("location") or {}
                if gloc.get("lat") is None or gloc.get("lng") is None:
                    continue
                dist = haversine_km(lat, lon, float(gloc["lat"]), float(gloc["lng"]))
                if dist > 0.4:
                    continue
                details = {
                    "rating": item.get("rating"),
                    "rating_scale": 5.0 if item.get("rating") is not None else None,
                    "review_count": item.get("user_ratings_total"),
                    "rating_source": "Google Places" if item.get("rating") is not None else None,
                    "price_level": item.get("price_level"),
                }
                photos = item.get("photos") or []
                if photos and photos[0].get("photo_reference"):
                    ref = photos[0]["photo_reference"]
                    details["image_url"] = (
                        f"https://maps.googleapis.com/maps/api/place/photo?maxwidth=640&photoreference={ref}&key={api_key}"
                    )
                    details["image_credit"] = "Google Places"
                break
    except Exception:
        details = {}
    _cache_set(cache_key, details)
    return details


def _fetch_hotels_with_status(
    city: str,
    lat: float,
    lon: float,
    limit: int = 6,
) -> tuple[list[dict[str, Any]], str]:
    """Retrieve nearby hotels sorted strictly by distance and report retrieval status."""
    valid = validate_coordinates(lat, lon)
    if not valid:
        return [], "no_coords"
    lat, lon = valid

    cache_key = f"hotels_v2:{lat:.3f},{lon:.3f}:{_norm(city)}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached, ("ok" if cached else "empty")

    raw_items: list[dict[str, Any]] = []
    wd_buckets = _wikidata_poi_fetch(lat, lon)
    raw_items.extend(wd_buckets.get("hotel", []))

    hotel_osm_values = {"hotel", "resort", "guest_house", "motel"}
    for deg_rad, max_km in ((0.08, 9.0), (0.22, 24.0), (0.38, 42.0)):
        nom_hotels = _nominatim_viewbox_query("hotel", lat, lon, deg_rad, max_km, limit=12)
        nom_resorts = _nominatim_viewbox_query("resort", lat, lon, deg_rad, max_km, limit=6) if len(nom_hotels) < 4 else []
        for row in nom_hotels + nom_resorts:
            if row.get("osm_key") == "wikidata" or (
                row.get("osm_key") == "tourism" and row.get("osm_value") in hotel_osm_values
            ):
                if not _NON_HOTEL_RE.search(row["name"]):
                    raw_items.append(row)
        if len(raw_items) >= limit:
            break

    photon_err = False
    if len(raw_items) < 3:
        ph_hotels, photon_err = _photon_poi_query("hotel", lat, lon, max_km=30.0, osm_tag="tourism:hotel", limit=10)
        for row in ph_hotels:
            if row.get("osm_value") in hotel_osm_values and not _NON_HOTEL_RE.search(row["name"]):
                raw_items.append(row)

    google_places_key = os.environ.get("GOOGLE_PLACES_API_KEY", "").strip()

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in sorted(raw_items, key=lambda x: x["distance_km"]):
        nm = _norm(item["name"])
        if not nm or nm in seen or _EVENT_OR_UNVISITABLE_RE.search(item["name"]) or _NON_HOTEL_RE.search(item["name"]):
            continue
        if any(haversine_km(item["lat"], item["lon"], d["lat"], d["lon"]) < 0.08 and _norm(d["name"]) == nm for d in deduped):
            continue
        seen.add(nm)

        tags = item.get("extratags") or {}
        stars = str(tags.get("stars") or "").strip() or None
        website = str(item.get("website") or tags.get("website") or tags.get("contact:website") or "").strip()
        phone = str(tags.get("phone") or tags.get("contact:phone") or "").strip()
        amenities = []
        if tags.get("internet_access") in {"wlan", "yes", "wifi"}:
            amenities.append("Wi-Fi")
        if tags.get("air_conditioning") == "yes":
            amenities.append("A/C")
        if tags.get("wheelchair") in {"yes", "limited"}:
            amenities.append("Accessible")
        if tags.get("restaurant") == "yes":
            amenities.append("Restaurant")
        if tags.get("swimming_pool") == "yes":
            amenities.append("Pool")

        cat_label = (item.get("osm_value") or "hotel").replace("_", " ").title()
        deduped.append(
            {
                "name": item["name"],
                "category": cat_label,
                "stars": stars,
                "rating": None,
                "rating_scale": None,
                "review_count": None,
                "rating_source": None,
                "review_summary": None,
                "address": item["address"] or item["city"] or city or "Address unavailable",
                "distance_km": item["distance_km"],
                "distance_note": "straight-line",
                "amenities": amenities,
                "website": website if website.startswith(("http://", "https://")) else "",
                "phone": phone,
                "price_tier": None,
                "image_url": item.get("image_url") or "",
                "image_credit": item.get("image_credit") or "",
                "lat": item["lat"],
                "lon": item["lon"],
                "source": "Wikidata" if item.get("osm_key") == "wikidata" else "OpenStreetMap",
            }
        )
        if len(deduped) >= limit:
            break

    # Optional enrichment: exact-property verified image (Wikipedia/Wikimedia) + Google Places ratings if key configured
    if deduped:
        with ThreadPoolExecutor(max_workers=6) as pool:
            img_futs = [
                pool.submit(_fetch_exact_wikipedia_image_for_entity, h["name"], h["lat"], h["lon"])
                if not h["image_url"]
                else None
                for h in deduped
            ]
            gp_futs = [
                pool.submit(_fetch_google_place_hotel_details, h["name"], h["lat"], h["lon"], google_places_key)
                if google_places_key
                else None
                for h in deduped
            ]
            for h, ifut, gfut in zip(deduped, img_futs, gp_futs):
                if ifut is not None:
                    url, credit = ifut.result()
                    if url:
                        h["image_url"] = url
                        h["image_credit"] = credit
                if gfut is not None:
                    gp = gfut.result()
                    if gp:
                        h.update({k: v for k, v in gp.items() if v is not None})
                        h["source"] = f"{h['source']} + Google Places"

    if deduped:
        _cache_set(cache_key, deduped)
        return deduped, "ok"
    if photon_err:
        return [], "unavailable"
    return [], "empty"


def fetch_enriched_hotels(
    city: str,
    lat: float,
    lon: float,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Retrieve nearby hotels sorted strictly by distance with honest rating/review/image verification."""
    items, _ = _fetch_hotels_with_status(city, lat, lon, limit=limit)
    return items


def _dedup_transport(items: list[dict[str, Any]], max_items: int = 4) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for it in sorted(items, key=lambda x: x["distance_km"]):
        nm = _norm(it["name"])
        if not nm or nm in seen:
            continue
        if any(haversine_km(it["lat"], it["lon"], e["lat"], e["lon"]) < 0.08 and _norm(e["name"]) == nm for e in out):
            continue
        seen.add(nm)
        out.append(it)
        if len(out) >= max_items:
            break
    return out


def _fetch_transportation_with_status(
    place_name: str,
    city: str,
    lat: float,
    lon: float,
    description: str = "",
) -> tuple[dict[str, Any], str]:
    """Category-based adaptive transportation discovery with Photon fallback and status tracking."""
    empty: dict[str, Any] = {
        "is_island": False,
        "bus": [],
        "rail": [],
        "metro": [],
        "ferry": [],
        "air": [],
        "categories": [],
    }
    valid = validate_coordinates(lat, lon)
    if not valid:
        return empty, "no_coords"
    lat, lon = valid

    is_island = bool(_ISLAND_HINT_RE.search(f"{place_name} {city} {description}"))
    cache_key = f"trans_v2:{lat:.3f},{lon:.3f}:{int(is_island)}"
    hit, cached = _cache_get(cache_key)
    if hit:
        return cached, ("ok" if cached.get("categories") else "empty")

    dist_note = "straight-line (water crossing required)" if is_island else "straight-line"
    wd = _wikidata_poi_fetch(lat, lon)

    def _finalize_item(row: dict[str, Any], default_cat: str) -> dict[str, Any]:
        tags = row.get("extratags") or {}
        return {
            "name": row["name"],
            "lat": row["lat"],
            "lon": row["lon"],
            "distance_km": row["distance_km"],
            "address": row.get("address") or row.get("city") or city or "",
            "osm_key": row.get("osm_key") or "",
            "osm_value": row.get("osm_value") or "",
            "category": row.get("category") or default_cat,
            "distance_note": dist_note,
            "routes": str(tags.get("route_ref") or "").strip() or None,
            "code": row.get("code") or str(tags.get("iata") or tags.get("ref") or "").strip() or None,
            "hours": str(tags.get("opening_hours") or "").strip() or None,
        }

    # Fetch Photon & Nominatim concurrently to slash latency
    with ThreadPoolExecutor(max_workers=3) as tpool:
        ph_bus_f = tpool.submit(_photon_poi_query, "bus", lat, lon, 15.0, "amenity:bus_station", 8)
        ph_rail_f = tpool.submit(_photon_poi_query, "station", lat, lon, 45.0, "railway:station", 8)
        ph_air_f = tpool.submit(_photon_poi_query, "airport", lat, lon, 100.0, "aeroway:aerodrome", 5)

        nom_bus_raw = _nominatim_viewbox_query("bus stop", lat, lon, 0.08, 10.0, limit=10)
        if len(nom_bus_raw) < 2:
            nom_bus_raw.extend(_nominatim_viewbox_query("bus station", lat, lon, 0.18, 22.0, limit=8))
        nom_taxi_raw = _nominatim_viewbox_query("taxi stand", lat, lon, 0.08, 10.0, limit=5)

        ph_bus, err_bus = ph_bus_f.result()
        ph_rail, err_rail = ph_rail_f.result()
        ph_air, err_air = ph_air_f.result()

    nom_bus = [
        r for r in nom_bus_raw + nom_taxi_raw + ph_bus
        if r.get("osm_value") in {"bus_stop", "bus_station", "taxi", "platform"}
        and not re.match(r"^(NH|SH|AH)\d+", r["name"], re.IGNORECASE)
    ]

    nom_rail_raw = _nominatim_viewbox_query("railway station", lat, lon, 0.16, 20.0, limit=10)
    if len(nom_rail_raw) < 2 and len(wd.get("rail", [])) < 2:
        nom_rail_raw.extend(_nominatim_viewbox_query("railway station", lat, lon, 0.45, 50.0, limit=8))
    nom_rail = [
        r for r in nom_rail_raw + ph_rail
        if r.get("osm_key") == "railway" or r.get("osm_value") in {"station", "halt", "train_station"}
    ]

    nom_ferry_raw = _nominatim_viewbox_query("ferry terminal", lat, lon, 0.14, 18.0, limit=8) if is_island or not wd.get("ferry") else []
    nom_ferry = [
        r for r in nom_ferry_raw
        if r.get("osm_value") in {"ferry_terminal", "pier", "marina", "dock", "harbour"}
        or any(k in r["name"].lower() for k in ("ferry", "terminal", "pier", "boat"))
    ]

    bus_raw = [_finalize_item(r, "Bus Station" if r.get("osm_key") == "wikidata" else ("Taxi Stand" if r.get("osm_value") == "taxi" else "Bus Stop")) for r in (wd.get("bus", []) + nom_bus)]
    bus_list = _dedup_transport(bus_raw, max_items=4)

    rail_raw = [_finalize_item(r, "Railway Station") for r in (wd.get("rail", []) + nom_rail) if r.get("osm_value") not in {"subway_entrance", "tram_stop"}]
    rail_list = _dedup_transport(rail_raw, max_items=4)

    metro_candidates = list(wd.get("metro", []))
    if not metro_candidates:
        metro_candidates = [
            r for r in _nominatim_viewbox_query("subway station", lat, lon, 0.10, 12.0, limit=6)
            if r.get("osm_key") == "railway" or r.get("osm_value") in {"station", "subway_entrance", "tram_stop", "halt"}
        ]
    rail_names = {_norm(r["name"]) for r in rail_list}
    metro_list = _dedup_transport(
        [_finalize_item(m, "Metro / Subway") for m in metro_candidates if _norm(m["name"]) not in rail_names],
        max_items=4,
    )

    ferry_raw = [_finalize_item(r, "Ferry Terminal") for r in (wd.get("ferry", []) + nom_ferry)]
    ferry_list = _dedup_transport(ferry_raw, max_items=4)

    air_candidates = list(wd.get("air", []))
    if not air_candidates:
        air_candidates = [
            r for r in (_nominatim_viewbox_query("airport", lat, lon, 0.70, 95.0, limit=6) + ph_air)
            if r.get("osm_key") == "aeroway" or r.get("osm_value") in {"aerodrome", "airport"}
        ]
    air_filtered = [
        _finalize_item(a, "Airport")
        for a in air_candidates
        if not any(bad in a["name"].lower() for bad in ("heliport", "helipad", "private", "hotel"))
    ] or [_finalize_item(a, "Airport") for a in air_candidates[:2]]
    air_list = _dedup_transport(air_filtered, max_items=3)

    cat_specs = [
        ("ferry", "Nearby Ferry Terminals", ferry_list),
        ("bus", "Nearby Bus Stops, Stations & Taxis", bus_list),
        ("metro", "Nearby Metro & Light Rail Stations", metro_list),
        ("rail", "Nearby Railway Stations", rail_list),
        ("air", "Nearby Airports", air_list),
    ]
    if not is_island:
        cat_specs = [
            ("bus", "Nearby Bus Stops, Stations & Taxis", bus_list),
            ("metro", "Nearby Metro & Light Rail Stations", metro_list),
            ("rail", "Nearby Railway Stations", rail_list),
            ("ferry", "Nearby Ferry Terminals", ferry_list),
            ("air", "Nearby Airports", air_list),
        ]

    categories: list[dict[str, Any]] = []
    for key, heading, items in cat_specs:
        if not items:
            continue
        if key == "ferry" and not is_island and items[0]["distance_km"] > 8.0:
            continue
        categories.append({"key": key, "heading": heading, "items": items})

    result = {
        "is_island": is_island,
        "bus": bus_list,
        "rail": rail_list,
        "metro": metro_list,
        "ferry": ferry_list,
        "air": air_list,
        "categories": categories,
    }
    if categories:
        _cache_set(cache_key, result)
        return result, "ok"
    if err_bus and err_rail and err_air:
        return result, "unavailable"
    return result, "empty"


def fetch_enriched_transportation(
    place_name: str,
    city: str,
    lat: float,
    lon: float,
    description: str = "",
) -> dict[str, Any]:
    """Category-based adaptive transportation discovery (bus stops/stations, taxi, rail, metro, ferry, airports)."""
    result, _ = _fetch_transportation_with_status(place_name, city, lat, lon, description=description)
    return result


def enrich_location_bundle(
    place_name: str,
    city: str,
    lat: float | None,
    lon: float | None,
    description: str = "",
    include_attractions: bool = True,
    include_hotels: bool = True,
    include_transport: bool = True,
) -> dict[str, Any]:
    """Run attraction, hotel, and categorized transportation enrichment concurrently with status tracking."""
    valid = validate_coordinates(lat, lon)
    if not valid:
        return {
            "attractions": [],
            "hotels": [],
            "transport": {"is_island": False, "categories": []},
            "status": {"attractions": "no_coords", "hotels": "no_coords", "transport": "no_coords"},
        }
    v_lat, v_lon = valid

    with ThreadPoolExecutor(max_workers=3) as pool:
        attr_fut = pool.submit(_fetch_attractions_with_status, place_name, v_lat, v_lon, 6) if include_attractions else None
        hotel_fut = pool.submit(_fetch_hotels_with_status, city, v_lat, v_lon, 6) if include_hotels else None
        trans_fut = pool.submit(_fetch_transportation_with_status, place_name, city, v_lat, v_lon, description) if include_transport else None

        attr_items, attr_status = attr_fut.result() if attr_fut else ([], "skipped")
        hotel_items, hotel_status = hotel_fut.result() if hotel_fut else ([], "skipped")
        trans_data, trans_status = trans_fut.result() if trans_fut else ({"is_island": False, "categories": []}, "skipped")

        return {
            "attractions": attr_items,
            "hotels": hotel_items,
            "transport": trans_data,
            "status": {
                "attractions": attr_status,
                "hotels": hotel_status,
                "transport": trans_status,
            },
        }
