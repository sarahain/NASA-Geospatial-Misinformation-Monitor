"""USGS Water Data OGC API (v1) connector.

Documented API: https://api.waterdata.usgs.gov/docs/ogcapi
OpenAPI:        https://api.waterdata.usgs.gov/ogcapi/v1/openapi?f=json

Collections used (all verified against the live ``/queryables`` and OpenAPI
documents on 2026-11-19, see docs/USGS_INTEGRATION.md):

* ``monitoring-locations``  station metadata (id, name, HUC, drainage area, ...)
* ``time-series-metadata``  which parameters / statistics a station records
* ``latest-continuous``     most recent instantaneous value per time series
* ``continuous``            instantaneous values (typically 15-min), UTC timestamps
* ``latest-daily``          most recent daily summary per time series
* ``daily``                 daily summaries; ``time`` is a *local calendar date*

Only documented query parameters are sent: ``f``, ``bbox``, ``limit``,
``skipGeometry``, ``properties``, ``time`` and queryable property names
(``monitoring_location_id``, ``parameter_code``, ``statistic_id``,
``site_type_code``). Pagination follows the ``rel=next`` link returned by the
server (cursor based); ``numberMatched`` is not returned by this API.

An API key is optional (``USGS_API_KEY``, sent as the ``X-Api-Key`` header);
without it the shared anonymous rate limit applies and 429 responses are
retried with backoff.
"""
import argparse
import bisect
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from http_utils import DiskCache, SourceError, get_json, QuotaExhausted

BASE_URL = "https://api.waterdata.usgs.gov/ogcapi/v1"
API_KEY_ENV = "USGS_API_KEY"
ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache" / "usgs"
STATION_PAGE_URL = "https://waterdata.usgs.gov/monitoring-location/{number}/"

COLLECTIONS = ("monitoring-locations", "time-series-metadata", "latest-continuous", "continuous",
               "latest-daily", "daily")
# Standard OGC API - Features parameters accepted by every items endpoint (OpenAPI).
STANDARD_PARAMS = {"f", "lang", "bbox", "limit", "crs", "bbox-crs", "properties", "skipGeometry", "sortby",
                   "offset", "datetime", "filter", "cursor", "api_key"}
# Queryable properties actually used by this connector, per collection (subset of /queryables).
USED_QUERYABLES = {
    "monitoring-locations": {"id", "site_type_code", "state_code", "hydrologic_unit_code"},
    "time-series-metadata": {"monitoring_location_id", "parameter_code", "statistic_id"},
    "latest-continuous": {"monitoring_location_id", "parameter_code", "statistic_id", "time"},
    "continuous": {"monitoring_location_id", "parameter_code", "statistic_id", "time"},
    "latest-daily": {"monitoring_location_id", "parameter_code", "statistic_id", "time"},
    "daily": {"monitoring_location_id", "parameter_code", "statistic_id", "time"},
}
MAX_LIMIT = 10000          # documented maximum for ``limit``
DEFAULT_MAX_PAGES = 20

# Cache lifetimes chosen to respect source publication frequency: continuous
# data is published roughly every 15 min-1 h, daily values once a day, station
# metadata rarely changes.
TTL_SECONDS = {"monitoring-locations": 7 * 86400, "time-series-metadata": 86400, "latest-continuous": 15 * 60,
               "continuous": 15 * 60, "latest-daily": 6 * 3600, "daily": 6 * 3600}

PARAMETERS = {
    "00060": {"name": "Streamflow (discharge)", "short": "streamflow"},
    "00065": {"name": "Gage height", "short": "gage_height"},
    "00045": {"name": "Precipitation (gauge total)", "short": "precipitation"},
    "00010": {"name": "Water temperature", "short": "water_temperature"},
    "63680": {"name": "Turbidity", "short": "turbidity"},
    "72019": {"name": "Depth to water level below land surface", "short": "groundwater_depth"},
}
STATISTICS = {"00001": "maximum", "00002": "minimum", "00003": "mean", "00008": "median", "00011": "instantaneous",
              "00021": "tidal high", "00024": "tidal low"}
DEFAULT_PARAMETERS = ("00060", "00065")

# USGS WaterWatch-style percentile classes (relative to the same calendar window
# in the station's own record). These describe how unusual a value is for that
# site; they are NOT flood or drought designations.
PERCENTILE_CLASSES = [(10, "much_below_normal"), (25, "below_normal"), (75, "normal"), (90, "above_normal"),
                      (100.0001, "much_above_normal")]
MIN_HISTORY_YEARS = 5


def _now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _join(values):
    if values is None:
        return None
    if isinstance(values, str):
        return values
    return ",".join(str(v) for v in values)


def bbox_param(bbox):
    """(min_lon, min_lat, max_lon, max_lat) -> 'a,b,c,d' with validation."""
    if isinstance(bbox, str):
        parts = [float(x) for x in bbox.split(",")]
    else:
        parts = [float(x) for x in bbox]
    if len(parts) != 4:
        raise ValueError("bbox needs 4 numbers: min_lon,min_lat,max_lon,max_lat")
    w, s, e, n = parts
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError(f"invalid bbox {parts}")
    return ",".join(f"{x:.5f}".rstrip("0").rstrip(".") for x in parts)


def validate_params(collection, params, queryables=None):
    """Refuse parameter names that are neither standard OGC parameters nor
    queryable properties of the collection (``queryables`` from the live
    ``/queryables`` document when available)."""
    if collection not in COLLECTIONS:
        raise ValueError(f"unsupported collection {collection!r}")
    allowed = STANDARD_PARAMS | (set(queryables) if queryables else USED_QUERYABLES[collection])
    bad = sorted(k for k in params if k not in allowed)
    if bad:
        raise ValueError(f"parameter(s) {bad} are not documented for collection {collection!r}")


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def normalize_station(feature, retrieved_at=None):
    p = feature.get("properties") or {}
    coords = (feature.get("geometry") or {}).get("coordinates") or [None, None]
    sid = feature.get("id") or p.get("id")
    number = p.get("monitoring_location_number") or (sid.split("-", 1)[1] if sid and "-" in sid else sid)
    return {
        "monitoring_location_id": sid,
        "agency_code": p.get("agency_code"),
        "monitoring_location_number": number,
        "monitoring_location_name": p.get("monitoring_location_name"),
        "site_type_code": p.get("site_type_code"),
        "site_type": p.get("site_type"),
        "state_name": p.get("state_name"),
        "county_name": p.get("county_name"),
        "hydrologic_unit_code": p.get("hydrologic_unit_code"),
        "drainage_area_sq_mi": _float(p.get("drainage_area")),
        "longitude": _float(coords[0]),
        "latitude": _float(coords[1]),
        "horizontal_positional_accuracy": p.get("horizontal_positional_accuracy"),
        "time_zone_abbreviation": p.get("time_zone_abbreviation"),
        "uses_daylight_savings": p.get("uses_daylight_savings"),
        "source_url": STATION_PAGE_URL.format(number=number) if number else None,
        "source_api": f"{BASE_URL}/collections/monitoring-locations/items/{sid}",
        "retrieved_at": retrieved_at or _now_iso(),
    }


def normalize_time_series(feature):
    p = feature.get("properties") or {}
    coords = (feature.get("geometry") or {}).get("coordinates") or [None, None]
    return {
        "longitude": _float(coords[0]),
        "latitude": _float(coords[1]),
        "time_series_id": feature.get("id") or p.get("id"),
        "monitoring_location_id": p.get("monitoring_location_id"),
        "parameter_code": p.get("parameter_code"),
        "parameter_name": p.get("parameter_name"),
        "parameter_description": p.get("parameter_description"),
        "statistic_id": p.get("statistic_id"),
        "unit_of_measure": p.get("unit_of_measure"),
        "computation_identifier": p.get("computation_identifier"),
        "computation_period_identifier": p.get("computation_period_identifier"),
        "begin": p.get("begin"),
        "end": p.get("end"),
        "primary": p.get("primary"),
        "thresholds": p.get("thresholds") or [],
        "last_modified": p.get("last_modified"),
    }


def normalize_observation(feature, collection, retrieved_at=None):
    """Normalize one daily/continuous feature.

    Continuous ``time`` values are RFC 3339 instants (kept in UTC, ``time_kind
    = instant``). Daily ``time`` values are local calendar dates at the
    station (``time_kind = daily``) and are deliberately *not* converted to an
    instant.
    """
    p = feature.get("properties") or {}
    coords = (feature.get("geometry") or {}).get("coordinates") or [None, None]
    daily = collection in ("daily", "latest-daily")
    raw_time = p.get("time")
    obs_time = None
    if raw_time and not daily:
        try:
            obs_time = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00")).astimezone(timezone.utc)
        except ValueError:
            obs_time = None
    pcode = p.get("parameter_code")
    return {
        "observation_id": feature.get("id"),
        "collection": collection,
        "time_kind": "daily" if daily else "instant",
        "time_series_id": p.get("time_series_id"),
        "monitoring_location_id": p.get("monitoring_location_id"),
        "parameter_code": pcode,
        "parameter_name": PARAMETERS.get(pcode, {}).get("name", pcode),
        "statistic_id": p.get("statistic_id"),
        "statistic": STATISTICS.get(p.get("statistic_id"), p.get("statistic_id")),
        "time": obs_time.isoformat() if obs_time else None,
        "date": str(raw_time)[:10] if daily and raw_time else (obs_time.date().isoformat() if obs_time else None),
        "value": _float(p.get("value")),
        "unit_of_measure": p.get("unit_of_measure"),
        "approval_status": p.get("approval_status"),
        "qualifier": p.get("qualifier") if not isinstance(p.get("qualifier"), list) else "|".join(p["qualifier"]),
        "last_modified": p.get("last_modified"),
        "longitude": _float(coords[0]),
        "latitude": _float(coords[1]),
        "source_api": f"{BASE_URL}/collections/{collection}/items",
        "retrieved_at": retrieved_at or _now_iso(),
    }


def dedupe_observations(records):
    """Drop repeated observations. The USGS feature ``id`` is the primary key;
    (time_series_id, time/date) is the fallback when an id is missing. When the
    same key appears twice the record with the newest ``last_modified`` wins
    (USGS revises provisional data)."""
    best = {}
    for r in records:
        key = r.get("observation_id") or (r.get("time_series_id"), r.get("time") or r.get("date"))
        prev = best.get(key)
        if prev is None or str(r.get("last_modified") or "") > str(prev.get("last_modified") or ""):
            best[key] = r
    return list(best.values())


def percentile_class(percentile):
    if percentile is None:
        return "unknown"
    for upper, label in PERCENTILE_CLASSES:
        if percentile < upper:
            return label
    return "much_above_normal"


def historical_context(value, history, target_date, window_days=7, min_years=MIN_HISTORY_YEARS):
    """Rank ``value`` against the station's own daily record for the same
    calendar window (±``window_days`` around ``target_date``'s day of year) in
    *other* years. Returns percentile + class, or a reason why not.

    ``history`` is a list of normalized daily observations (same parameter,
    statistic and unit as ``value``).
    """
    if value is None:
        return {"status": "no_value", "percentile": None, "class": "unknown", "n": 0, "years": 0}
    if isinstance(target_date, str):
        target_date = date.fromisoformat(target_date[:10])
    doy = target_date.timetuple().tm_yday
    sample, years = [], set()
    for r in history:
        if r.get("value") is None or not r.get("date"):
            continue
        d = date.fromisoformat(r["date"])
        if d.year == target_date.year:
            continue
        delta = abs(d.timetuple().tm_yday - doy)
        if min(delta, 365 - delta) <= window_days:
            sample.append(r["value"])
            years.add(d.year)
    if len(years) < min_years:
        return {"status": "insufficient_history", "percentile": None, "class": "unknown", "n": len(sample),
                "years": len(years)}
    sample.sort()
    pct = 100.0 * bisect.bisect_left(sample, value) / len(sample)
    return {"status": "ok", "percentile": round(pct, 1), "class": percentile_class(pct), "n": len(sample),
            "years": len(years), "window_days": window_days,
            "median": sample[len(sample) // 2], "p10": sample[int(0.1 * (len(sample) - 1))],
            "p90": sample[int(0.9 * (len(sample) - 1))]}


def trend(observations, min_points=3):
    """Simple change over a continuous series: first vs last value and the
    least-squares slope per hour. Returns None with too few points."""
    pts = sorted((r["time"], r["value"]) for r in observations if r.get("value") is not None and r.get("time"))
    if len(pts) < min_points:
        return None
    t0 = datetime.fromisoformat(pts[0][0])
    xs = [(datetime.fromisoformat(t) - t0).total_seconds() / 3600 for t, _ in pts]
    ys = [v for _, v in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    first, last = ys[0], ys[-1]
    rel = (last - first) / abs(first) if first else None
    return {"first_time": pts[0][0], "last_time": pts[-1][0], "first": first, "last": last,
            "change": last - first, "relative_change": rel, "slope_per_hour": slope, "n": n,
            "hours": xs[-1]}


class USGSClient:
    """Thin, cached client for the six collections listed in the module doc."""

    def __init__(self, api_key=None, session=None, cache_dir=CACHE_DIR, use_cache=True,
                 max_pages=DEFAULT_MAX_PAGES, sleep=None, base_url=BASE_URL):
        self.api_key = api_key if api_key is not None else os.environ.get(API_KEY_ENV, "")
        self.session = session
        self.cache = DiskCache(cache_dir) if use_cache and cache_dir else None
        self.max_pages = max_pages
        self.sleep = sleep
        self.base_url = base_url.rstrip("/")
        self.requests_made = 0
        self.last_error = None

    # ------------------------------------------------------------ transport
    def _headers(self):
        h = {"Accept": "application/geo+json, application/json",
             "User-Agent": "nasa-geospatial-misinformation-monitor (Kean University research)"}
        if self.api_key:
            h["X-Api-Key"] = self.api_key
        return h

    def _get(self, url, params=None):
        kwargs = {"params": params, "headers": self._headers(), "session": self.session}
        if self.sleep is not None:
            kwargs["sleep"] = self.sleep
        self.requests_made += 1
        return get_json(url, **kwargs)

    def items(self, collection, params, max_items=None, ttl=None):
        """Return (features, meta) for ``collection`` following ``next`` links.

        ``meta`` has ``pages``, ``truncated`` (stopped by max_items/max_pages),
        ``url`` and ``from_cache``.
        """
        params = {k: v for k, v in params.items() if v not in (None, "")}
        validate_params(collection, params)
        params.setdefault("f", "json")
        params["limit"] = min(int(params.get("limit", 1000)), MAX_LIMIT)
        url = f"{self.base_url}/collections/{collection}/items"
        ttl = TTL_SECONDS.get(collection, 3600) if ttl is None else ttl
        cache_key = dict(params, _max_items=max_items or 0, _max_pages=self.max_pages)
        if self.cache:
            hit = self.cache.get(url, cache_key, ttl)
            if hit is not None:
                return hit["features"], dict(hit["meta"], from_cache=True)

        features, pages, next_url, next_params, truncated = [], 0, url, params, False
        while next_url:
            payload = self._get(next_url, next_params)
            if not isinstance(payload, dict) or "features" not in payload:
                raise SourceError("invalid_response", f"no 'features' in response from {collection}", 200, next_url)
            features.extend(payload["features"])
            pages += 1
            nxt = next((l.get("href") for l in payload.get("links", []) if l.get("rel") == "next"), None)
            if max_items and len(features) >= max_items:
                features, truncated = features[:max_items], bool(nxt) or len(features) > max_items
                break
            if nxt and pages >= self.max_pages:
                truncated = True
                break
            next_url, next_params = nxt, None   # the next link already carries every parameter + cursor
        meta = {"pages": pages, "truncated": truncated, "url": url, "params": params, "from_cache": False,
                "retrieved_at": _now_iso()}
        if self.cache:
            self.cache.put(url, cache_key, {"features": features, "meta": meta})
        return features, meta

    def queryables(self, collection):
        payload = self._get(f"{self.base_url}/collections/{collection}/queryables", {"f": "json"})
        return set((payload or {}).get("properties", {}))

    # ------------------------------------------------------------- stations
    def stations(self, bbox=None, ids=None, site_type_code="ST", max_items=2000):
        params = {"bbox": bbox_param(bbox) if bbox else None, "id": _join(ids), "site_type_code": site_type_code,
                  "limit": min(max_items, 1000)}
        feats, meta = self.items("monitoring-locations", params, max_items=max_items)
        ts = meta.get("retrieved_at")
        return [normalize_station(f, ts) for f in feats], meta

    def station_parameters(self, monitoring_location_id):
        params = {"monitoring_location_id": monitoring_location_id, "skipGeometry": "true", "limit": 200}
        feats, meta = self.items("time-series-metadata", params)
        return [normalize_time_series(f) for f in feats], meta

    def series_in_bbox(self, bbox, parameter_codes=("00060", "00065"), max_items=2000):
        """Time series (with station coordinates and begin/end coverage) inside
        ``bbox`` -- one request finds which nearby gauges actually measured a
        parameter at a given date, instead of probing every station."""
        params = {"bbox": bbox_param(bbox), "parameter_code": _join(parameter_codes), "limit": 1000}
        feats, meta = self.items("time-series-metadata", params, max_items=max_items)
        return [normalize_time_series(f) for f in feats], meta

    # --------------------------------------------------------- observations
    def _obs(self, collection, max_items=None, **params):
        feats, meta = self.items(collection, params, max_items=max_items)
        ts = meta.get("retrieved_at")
        return dedupe_observations([normalize_observation(f, collection, ts) for f in feats]), meta

    def latest_continuous(self, bbox=None, ids=None, parameter_codes=DEFAULT_PARAMETERS, max_items=5000):
        return self._obs("latest-continuous", max_items=max_items, bbox=bbox_param(bbox) if bbox else None,
                         monitoring_location_id=_join(ids), parameter_code=_join(parameter_codes), limit=1000)

    def continuous(self, monitoring_location_id, parameter_code="00060", time="P7D", max_items=20000):
        """Instantaneous values. ``time`` is an RFC 3339 interval or ISO 8601
        duration (``P7D``, ``PT36H``), as documented for the ``time`` parameter."""
        return self._obs("continuous", max_items=max_items, monitoring_location_id=monitoring_location_id,
                         parameter_code=parameter_code, time=time, skipGeometry="true", limit=MAX_LIMIT)

    def latest_daily(self, bbox=None, ids=None, parameter_codes=DEFAULT_PARAMETERS, statistic_id="00003",
                     max_items=5000):
        return self._obs("latest-daily", max_items=max_items, bbox=bbox_param(bbox) if bbox else None,
                         monitoring_location_id=_join(ids), parameter_code=_join(parameter_codes),
                         statistic_id=statistic_id, limit=1000)

    def daily(self, monitoring_location_id, parameter_code="00060", start=None, end=None, statistic_id="00003",
              max_items=40000):
        end = end or date.today().isoformat()
        start = start or (date.fromisoformat(str(end)[:10]) - timedelta(days=30)).isoformat()
        return self._obs("daily", max_items=max_items, monitoring_location_id=monitoring_location_id,
                         parameter_code=parameter_code, statistic_id=statistic_id, time=f"{start}/{end}",
                         skipGeometry="true", limit=MAX_LIMIT)

    def history_for_context(self, monitoring_location_id, parameter_code, target_date, years=10):
        target = date.fromisoformat(str(target_date)[:10])
        start = date(target.year - years, 1, 1).isoformat()
        return self.daily(monitoring_location_id, parameter_code, start=start, end=target.isoformat())


# ------------------------------------------------------------------ helpers
# Coarse boxes for areas with USGS water monitoring (US states and territories).
COVERAGE_BOXES = {
    "contiguous US": (-125.0, 24.3, -66.8, 49.5),
    "Alaska": (-180.0, 51.0, -129.0, 71.6),
    "Hawaii": (-160.6, 18.8, -154.7, 22.4),
    "Puerto Rico + USVI": (-67.5, 17.6, -64.5, 18.6),
    "Guam + N. Mariana Is.": (144.5, 13.2, 146.1, 20.6),
    "American Samoa": (-171.2, -14.6, -169.4, -14.1),
}


def in_usgs_coverage(lat, lon):
    """True when (lat, lon) is inside a coarse US/territory box. Boxes include
    some neighbouring land/sea (e.g. southern Canada edges), which only costs an
    API call that returns no gauges; points outside are skipped without a request."""
    return any(w <= lon <= e and s <= lat <= n for w, s, e, n in COVERAGE_BOXES.values())


def haversine_km(lat1, lon1, lat2, lon2):
    from math import asin, cos, radians, sin, sqrt
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * asin(sqrt(a))


def bbox_around(lat, lon, km):
    from math import cos, radians
    dlat = km / 111.0
    dlon = km / (111.0 * max(cos(radians(lat)), 0.01))
    return (max(-180, lon - dlon), max(-90, lat - dlat), min(180, lon + dlon), min(90, lat + dlat))


def _cli(argv=None):
    ap = argparse.ArgumentParser(description="Query the USGS Water Data OGC API (live).")
    ap.add_argument("command", choices=["stations", "parameters", "latest", "continuous", "daily"])
    ap.add_argument("--bbox", help="min_lon,min_lat,max_lon,max_lat")
    ap.add_argument("--site", help="monitoring location id, e.g. USGS-01407500")
    ap.add_argument("--parameter", default="00060")
    ap.add_argument("--time", default="P2D", help="continuous: ISO 8601 duration or interval")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args(argv)
    c = USGSClient(use_cache=not args.no_cache)
    if args.command == "stations":
        rows, meta = c.stations(bbox=args.bbox, ids=args.site, max_items=args.limit)
    elif args.command == "parameters":
        rows, meta = c.station_parameters(args.site)
    elif args.command == "latest":
        rows, meta = c.latest_continuous(bbox=args.bbox, ids=args.site, parameter_codes=args.parameter.split(","),
                                         max_items=args.limit)
    elif args.command == "continuous":
        rows, meta = c.continuous(args.site, args.parameter, time=args.time)
    else:
        rows, meta = c.daily(args.site, args.parameter, start=args.start, end=args.end)
    print(json.dumps({"meta": {k: v for k, v in meta.items() if k != "params"}, "count": len(rows),
                      "records": rows[: args.limit]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
