"""Standardized evidence records and source adapters.

Every evidence source is exposed through the same interface so the fusion
engine (``evidence_fusion.py``) never needs source-specific code:

    adapter.available()      -> (bool, reason)      key / coverage preconditions
    adapter.probe()          -> dict                 live connectivity check
    adapter.fetch(claim)     -> [EvidenceRecord]     observations for one claim
    adapter.from_record(rec) -> [EvidenceRecord]     convert stored pipeline output

Two kinds of adapter exist:

* *stored* adapters convert what the Weeks 5-7 pipeline already retrieved
  (FIRMS detections, USGS gauge assessments, FloodNet events, Open-Meteo ERA5)
  into ``EvidenceRecord`` objects - no network access;
* *live* adapters query a source directly: NWS Local Storm Reports (Iowa
  Environmental Mesonet archive) and NASA POWER daily meteorology. Both are
  free, keyless and historical, with responses cached on disk.

Sources that need credentials this project does not have (AirNow, EPA AQS,
OPERA DSWx via Earthdata) are declared with ``available() == False`` and never
return data. Nothing here fabricates an observation: a failed or empty request
yields an empty list.

``relation`` states what an observation means for the claim:
    supports     direct observation of the claimed hazard at the place/time
    context      consistent conditions (e.g. heavy rain for a flood claim)
    neutral      an observation exists but does not settle the claim
    contradicts  positive evidence against the specific assertion
"""
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone

from geopy.distance import geodesic

import http_utils
import paths
import weather_verification as wth
import week7_evidence as wev

RELATIONS = ("supports", "context", "neutral", "contradicts")
USER_AGENT = {"User-Agent": "NASA-Geospatial-Misinformation-Monitor/1.0 (university research)"}
WATER_CATEGORIES = ("flood", "hydrology", "drought")


@dataclass
class EvidenceRecord:
    source_name: str
    product_id: str
    source_reference: str
    independence_group: str
    family: str
    relation: str
    assertion_addressed: str
    claim_categories: tuple = ()
    observation_id: str = None
    observation_time: str = None
    publication_time: str = None
    publication_time_known: bool = False
    available_when_posted: bool = False
    retrieved_at: str = None
    latitude: float = None
    longitude: float = None
    geometry: dict = None
    spatial_resolution_m: float = None
    measurement: str = None
    value: float = None
    units: str = None
    quality_flags: dict = field(default_factory=dict)
    quality: float = 1.0
    temporal_coverage: tuple = None
    distance_km: float = None
    time_offset_hours: float = None
    limitations: tuple = ()

    def to_dict(self):
        return asdict(self)


def record_from_dict(d):
    names = EvidenceRecord.__dataclass_fields__
    return EvidenceRecord(**{k: v for k, v in d.items() if k in names})


def geodesic_km(lat1, lon1, lat2, lon2):
    """WGS-84 ellipsoidal distance (geographiclib via geopy)."""
    return geodesic((lat1, lon1), (lat2, lon2)).km


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _oid(*parts):
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _day(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def claim_window(claim, pad_days=1):
    """(start, end) dates around the claimed event, widened by the date uncertainty."""
    d0 = _day(claim.get("event_date"))
    if d0 is None:
        return None
    pad = pad_days + int(claim.get("date_uncertainty_days") or claim.get("uncertainty_days") or 0)
    return d0 - timedelta(days=pad), d0 + timedelta(days=pad)


def _coords(claim):
    lat, lon = _num(claim.get("latitude")), _num(claim.get("longitude"))
    return (lat, lon) if lat is not None and lon is not None else None


class EvidenceAdapter:
    name = ""
    product_id = ""
    reference = ""
    independence_group = ""
    categories = ()
    spatial_resolution_m = None
    requires_env = ()
    limitations = ()
    probe_url = None
    live = False

    def available(self):
        missing = [k for k in self.requires_env if not os.environ.get(k)]
        return (not missing, f"missing credentials: {', '.join(missing)}" if missing else "ok")

    def probe(self, session=None):
        """Connectivity check; never raises."""
        ok, reason = self.available()
        if not ok:
            return {"ok": False, "state": "blocked", "detail": reason}
        if not self.probe_url:
            return {"ok": True, "state": "local", "detail": "no network probe (stored data)"}
        import requests
        t0 = time.time()
        try:
            r = (session or requests).get(self.probe_url, timeout=20, headers=USER_AGENT)
            return {"ok": r.status_code == 200, "state": "connected" if r.status_code == 200 else "error",
                    "detail": f"HTTP {r.status_code}", "ms": int((time.time() - t0) * 1000)}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "state": "unreachable", "detail": type(exc).__name__}

    def fetch(self, claim, session=None):
        return []

    def from_record(self, rec, **stores):
        return []

    def _record(self, relation, assertion, **kw):
        kw.setdefault("spatial_resolution_m", self.spatial_resolution_m)
        kw.setdefault("limitations", tuple(self.limitations))
        return EvidenceRecord(source_name=self.name, product_id=kw.pop("product_id", self.product_id),
                              source_reference=kw.pop("source_reference", self.reference),
                              independence_group=self.independence_group, family=kw.pop("family", self.name),
                              relation=relation, assertion_addressed=assertion,
                              claim_categories=tuple(self.categories), **kw)


# ------------------------------------------------------------------ stored
def firms_quality(sensor, confidence, frp):
    """Detection quality in [0, 1] from the FIRMS confidence field (VIIRS
    l/n/h classes, MODIS 0-100) with a small penalty for very low FRP."""
    conf = str(confidence or "").strip().lower()
    if sensor == "VIIRS":
        q = {"h": 1.0, "n": 0.8, "l": 0.4}.get(conf, 0.6)
    else:
        num = _num(confidence)
        q = min(1.0, max(0.2, num / 100.0)) if num is not None else 0.6
    frp = _num(frp)
    return round(q * (0.85 if frp is not None and frp < 1.0 else 1.0), 3)


class FirmsAdapter(EvidenceAdapter):
    name = "NASA FIRMS active fire"
    reference = "https://firms.modaps.eosdis.nasa.gov/"
    independence_group = "satellite_active_fire"
    categories = ("wildfire",)
    requires_env = ("FIRMS_MAP_KEY",)

    @property
    def probe_url(self):   # the key is part of the URL path; it is never logged or returned
        return f"https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/{os.environ.get('FIRMS_MAP_KEY', '')}/all"

    limitations = ("Thermal anomalies only: small, short-lived or cloud-obscured fires are missed.",
                   "A detection shows that something was burning, not its cause, size or damage.")
    RESOLUTION = {"VIIRS": 375.0, "MODIS": 1000.0}

    def from_record(self, rec, det_store=None, **_):
        if rec.get("category") != "wildfire":
            return []
        pid, ev = str(rec.get("claim_id")), rec.get("evidence") or {}
        posted = wev._parse_dt(rec.get("published_at"))
        out = []
        for sensor in ("VIIRS", "MODIS"):
            prefix = sensor.lower()
            status = ev.get(f"{prefix}_status")
            if status in (None, "", "no_key"):
                continue
            source = ev.get(f"{prefix}_source") or sensor
            nrt = str(source).endswith("_NRT")
            common = dict(family=prefix, product_id=source, spatial_resolution_m=self.RESOLUTION[sensor],
                          retrieved_at=rec.get("processed_at"), units="MW (fire radiative power)",
                          measurement="active_fire_detection")
            dets = ((det_store or {}).get(pid) or {}).get(sensor) or []
            for d in dets:
                try:
                    acq = datetime.strptime(f"{d['acq_date']} {str(d.get('acq_time', '')).zfill(4)}",
                                            "%Y-%m-%d %H%M").replace(tzinfo=timezone.utc)
                except (ValueError, KeyError):
                    acq = None
                pub = acq + wev.FIRMS_NRT_PUBLIC_LAG if (acq and nrt) else None
                out.append(self._record(
                    "supports" if d.get("matched") else "neutral",
                    "thermal anomaly near the claimed place and time",
                    observation_id=_oid(pid, sensor, d.get("acq_date"), d.get("acq_time"), d.get("latitude"),
                                        d.get("longitude")),
                    observation_time=acq.isoformat() if acq else None,
                    publication_time=pub.isoformat() if pub else None,
                    available_when_posted=bool(pub and posted and pub <= posted),
                    latitude=_num(d.get("latitude")), longitude=_num(d.get("longitude")), value=_num(d.get("frp")),
                    quality_flags={"confidence": d.get("confidence"), "frp": d.get("frp"),
                                   "satellite": d.get("satellite"), "processing": "NRT" if nrt else "SP"},
                    quality=firms_quality(sensor, d.get("confidence"), d.get("frp")),
                    distance_km=_num(d.get("distance_km")), time_offset_hours=_num(d.get("hours_diff")), **common))
            if not dets and status == "ok" and ev.get(f"{prefix}_detections_total"):
                matched = bool(ev.get(f"{prefix}_detections_matched"))
                out.append(self._record(
                    "supports" if matched else "neutral", "thermal anomaly summary near the claimed place and time",
                    observation_id=_oid(pid, sensor, "summary"),
                    observation_time=ev.get(f"{prefix}_observation_date") or None,
                    value=_num(ev.get(f"{prefix}_max_frp")),
                    quality_flags={"summary_only": True, "detections_matched": ev.get(f"{prefix}_detections_matched")},
                    quality=0.6, distance_km=_num(ev.get(f"{prefix}_nearest_km")),
                    time_offset_hours=_num(ev.get(f"{prefix}_nearest_hours")), **common))
        return out


class UsgsWaterAdapter(EvidenceAdapter):
    name = "USGS Water Data"
    product_id = "OGC API v1 continuous + daily values"
    reference = "https://api.waterdata.usgs.gov/ogcapi/v1/"
    independence_group = "stream_gauge"
    categories = WATER_CATEGORIES
    probe_url = "https://api.waterdata.usgs.gov/ogcapi/v1/collections?f=json"
    limitations = ("Point measurement of one stream; says nothing about streets or other rivers.",
                   "United States only.")
    RELEVANCE_QUALITY = {"named_waterbody_match": 1.0, "nearby_station": 0.7}

    def from_record(self, rec, **_):
        ev = rec.get("evidence") or {}
        if rec.get("category") not in WATER_CATEGORIES or not ev.get("station_id"):
            return []
        link = wev._water_links(rec)[0]
        verdict = rec.get("verdict")
        relation = {"Supported": "supports", "Contradicted": "contradicts"}.get(verdict, "neutral")
        times = [m.get("time") for m in rec.get("measurements") or [] if m.get("time")]
        approved = str(ev.get("approval_status") or "").lower() == "approved"
        quality = self.RELEVANCE_QUALITY.get(ev.get("hydrologic_relevance"), 0.6) * (1.0 if approved else 0.9)
        return [self._record(
            relation, link["assertion_addressed"], family=f"usgs:{ev.get('parameter_code')}",
            product_id=f"{ev.get('station_id')} parameter {ev.get('parameter_code')} ({ev.get('series_kind')})",
            source_reference=ev.get("station_url") or ev.get("source_url") or self.reference,
            observation_id=link["observation_id"], observation_time=link["acquisition_time"],
            publication_time=link["publication_time"], available_when_posted=link["available_when_posted"],
            retrieved_at=link["retrieved_at"], measurement=ev.get("parameter"), value=_num(ev.get("peak_value")),
            units=ev.get("unit"), quality_flags=link["quality_flags"], quality=round(quality, 3),
            temporal_coverage=(min(times), max(times)) if times else None,
            distance_km=_num(link["distance_km"]), time_offset_hours=_num(link["temporal_offset_hours"]))]


class FloodNetAdapter(EvidenceAdapter):
    name = "FloodNet NYC street sensors"
    product_id = "NYC Open Data aq7i-eu5q (events), kb2e-tjy3 (sensors)"
    reference = "https://data.cityofnewyork.us/resource/aq7i-eu5q.json"
    independence_group = "street_flood_sensor"
    categories = ("flood",)
    spatial_resolution_m = 50.0
    probe_url = "https://data.cityofnewyork.us/resource/kb2e-tjy3.json?$limit=1"
    limitations = ("Covers only instrumented intersections in New York City.",
                   "Quality-controlled event summaries are published after the event.")

    def from_record(self, rec, floodnet=None, **_):
        fn = (floodnet or {}).get(str(rec.get("claim_id")))
        if not fn:
            return []
        windows = fn.get("event_windows") or []
        starts = sorted(w.get("start") for w in windows if w.get("start"))
        ends = sorted(w.get("end") for w in windows if w.get("end"))
        return [self._record(
            "supports" if fn.get("verdict") == "Supported" else "neutral",
            "street flood depth recorded at a sensor near the claimed place during the claim window",
            observation_id=_oid(rec.get("claim_id"), "floodnet", fn.get("sensor_ids")),
            observation_time=starts[-1] if starts else None, measurement="max flood depth",
            value=_num(fn.get("max_depth_in")), units="in",
            quality_flags={"events_found": fn.get("events_found"), "sensors_checked": fn.get("sensors_checked"),
                           "sensor_ids": fn.get("sensor_ids"), "named_place_match": fn.get("named_place_match")},
            temporal_coverage=(starts[0], ends[-1]) if starts and ends else None,
            distance_km=_num(fn.get("nearest_sensor_km")))]


class OpenMeteoAdapter(EvidenceAdapter):
    name = "Open-Meteo archive (ERA5 reanalysis)"
    product_id = "ERA5 daily precipitation_sum, wind_speed_10m_max"
    reference = wth.ARCHIVE_URL
    independence_group = "weather_reanalysis"
    categories = ("severe_weather", "flood")
    spatial_resolution_m = 25000.0
    probe_url = ("https://archive-api.open-meteo.com/v1/archive?latitude=40.7&longitude=-74&start_date=2025-01-01"
                 "&end_date=2025-01-01&daily=precipitation_sum")
    limitations = ("Gridded model reanalysis (~25 km), not a station or storm report.",
                   "Cannot confirm tornadoes, hail, lightning or local damage.",
                   "Published days after the event: retrospective evidence only.")

    def from_record(self, rec, **_):
        ev = rec.get("evidence") or {}
        out = []
        if rec.get("category") == "severe_weather" and ev.get("series"):
            relation = "supports" if rec.get("verdict") == "Supported" else "neutral"
            for m in rec.get("measurements") or []:
                out.append(self._record(
                    relation, "daily wind / precipitation extremes at the claimed place and date", family="era5",
                    observation_id=_oid(rec.get("claim_id"), "era5", m.get("type"), m.get("date")),
                    observation_time=m.get("date"), retrieved_at=ev.get("retrieved_at"),
                    latitude=_num(ev.get("grid_lat")), longitude=_num(ev.get("grid_lon")),
                    measurement=m.get("type"), value=_num(m.get("value")),
                    units="mm" if "precip" in str(m.get("type")) else "km/h", quality=0.7,
                    quality_flags={"window_days": ev.get("window_days")}))
        pc = ev.get("precipitation_context")
        if pc:
            heavy = (_num(pc.get("max_daily_mm")) or 0) >= wth.HEAVY_RAIN_MM
            out.append(self._record(
                "context" if heavy else "neutral", "daily precipitation at the claimed place and date",
                family="era5", observation_id=_oid(rec.get("claim_id"), "era5", "precip", pc.get("date")),
                observation_time=pc.get("date"), retrieved_at=pc.get("retrieved_at"),
                measurement="precipitation_sum_mm", value=_num(pc.get("max_daily_mm")), units="mm", quality=0.7,
                quality_flags={"heavy_rain_threshold_mm": wth.HEAVY_RAIN_MM}))
        return out


# -------------------------------------------------------------------- live
LSR_TYPES = {
    "flood": {"FLOOD", "FLASH FLOOD", "COASTAL FLOOD", "STORM SURGE", "DEBRIS FLOW", "LAKESHORE FLOOD"},
    "tornado": {"TORNADO", "FUNNEL CLOUD", "WATERSPOUT"},
    "hail": {"HAIL", "MARINE HAIL"},
    "wind": {"TSTM WND GST", "TSTM WND DMG", "NON-TSTM WND GST", "NON-TSTM WND DMG", "HIGH SUST WINDS",
             "MARINE TSTM WIND", "HURRICANE", "TROPICAL STORM"},
    "rain": {"HEAVY RAIN", "RAIN"},
    "wildfire": {"WILDFIRE"},
    "lightning": {"LIGHTNING"},
}
LSR_KEYWORDS = {
    "tornado": ("tornado", "twister", "funnel cloud", "waterspout"),
    "hail": ("hail",),
    "flood": ("flood", "flooding", "flooded", "storm surge", "underwater", "inundat"),
    "wind": ("hurricane", "tropical storm", "typhoon", "cyclone", "wind", "gust", "derecho"),
    "rain": ("rain", "downpour", "deluge"),
    "lightning": ("lightning",),
}
# Report classes that are consistent with a category without observing it directly.
LSR_CONTEXT = {"flood": ("rain",), "hydrology": ("rain",), "wildfire": (),
               "severe_weather": ("tornado", "hail", "wind", "rain", "flood", "lightning")}


def lsr_subtypes(claim):
    """Storm-report classes that directly address what the claim asserts."""
    text = (claim.get("text") or claim.get("original_claim") or "").lower()
    found = [k for k, words in LSR_KEYWORDS.items() if any(w in text for w in words)]
    cat = claim.get("category")
    if cat in ("flood", "hydrology"):
        return ("flood",) + tuple(k for k in found if k == "rain")
    if cat == "wildfire":
        return ("wildfire",)
    return tuple(found)


def in_us(lat, lon):
    """Rough NWS coverage box (CONUS, Alaska, Hawaii, Puerto Rico)."""
    return 17.0 <= lat <= 72.0 and -180.0 <= lon <= -64.0


class StormReportAdapter(EvidenceAdapter):
    """NWS Local Storm Reports from the Iowa Environmental Mesonet archive.

    Reports are filed by NWS offices from spotters, emergency managers, law
    enforcement and the public; they are an independent ground-observation
    family (not derived from satellites, gauges or reanalysis)."""

    name = "NWS Local Storm Reports (IEM archive)"
    product_id = "NWS LSR"
    reference = "https://mesonet.agron.iastate.edu/geojson/lsr.geojson"
    independence_group = "storm_report"
    categories = ("flood", "hydrology", "severe_weather", "wildfire")
    probe_url = "https://mesonet.agron.iastate.edu/geojson/lsr.geojson?sts=2025-01-01T00:00Z&ets=2025-01-01T01:00Z"
    limitations = ("United States only; reports exist where someone reported, so absence is not evidence.",
                   "Report locations are approximate (often '2 SE Town').",
                   "A report within the radius confirms that hazard nearby, not every detail of the post.")
    live = True
    RADIUS_KM = 40.0
    PAD_DAYS = 1
    SETTLED_AFTER_DAYS = 14

    def __init__(self, cache_dir=None, radius_km=None, pad_days=None):
        self.cache = http_utils.DiskCache(cache_dir or paths.CACHE / "iem_lsr")
        self.radius_km = radius_km or self.RADIUS_KM
        self.pad_days = self.PAD_DAYS if pad_days is None else pad_days

    def day_reports(self, day, session=None, today=None):
        """All US storm reports valid on one UTC day (cached; past days are permanent)."""
        params = {"sts": f"{day.isoformat()}T00:00Z", "ets": f"{(day + timedelta(days=1)).isoformat()}T00:00Z"}
        settled = ((today or date.today()) - day).days > self.SETTLED_AFTER_DAYS
        cached = self.cache.get(self.reference, params, ttl_seconds=10 ** 10 if settled else 3600)
        if cached is not None:
            return cached
        data = http_utils.get_json(self.reference, params=params, headers=USER_AGENT, session=session, timeout=90)
        reports = [f["properties"] for f in data.get("features") or [] if f.get("properties")]
        self.cache.put(self.reference, params, reports)
        return reports

    def fetch(self, claim, session=None, today=None):
        coords, window = _coords(claim), claim_window(claim, self.pad_days)
        if not coords or not window or not in_us(*coords):
            return []
        wanted = lsr_subtypes(claim)
        direct = set().union(*(LSR_TYPES[k] for k in wanted)) if wanted else set()
        related = LSR_CONTEXT.get(claim.get("category"), ())
        hazard_types = direct | (set().union(*(LSR_TYPES[k] for k in related)) if related else set())
        d0 = _day(claim.get("event_date"))
        posted = wev._parse_dt(claim.get("published_at"))
        out, day = [], window[0]
        while day <= window[1]:
            try:
                reports = self.day_reports(day, session=session, today=today)
            except http_utils.SourceError:
                reports = []
            for r in reports:
                lat, lon, typ = _num(r.get("lat")), _num(r.get("lon")), str(r.get("typetext") or "").upper()
                if lat is None or lon is None or typ not in hazard_types:
                    continue
                if abs(lat - coords[0]) > 1.0 or abs(lon - coords[1]) > 1.5:
                    continue
                dist = geodesic_km(coords[0], coords[1], lat, lon)
                if dist > self.radius_km:
                    continue
                valid = wev._parse_dt(r.get("valid"))
                offset = (valid.date() - d0).days * 24.0 if valid and d0 else None
                try:    # product ids start with the UTC issuance time, e.g. 202510310252-KOKX-NWUS51-LSROKX
                    issued = datetime.strptime(str(r.get("product_id") or "")[:12], "%Y%m%d%H%M").replace(
                        tzinfo=timezone.utc)
                except ValueError:
                    issued = None
                out.append(self._record(
                    "supports" if typ in direct else "context",
                    f"NWS storm report of type {typ} within {self.radius_km:.0f} km of the claimed place",
                    family="lsr", product_id=r.get("product_id") or self.product_id,
                    observation_id=_oid("lsr", r.get("product_id"), r.get("valid"), lat, lon, typ),
                    observation_time=r.get("valid"), retrieved_at=_now(), latitude=lat, longitude=lon,
                    publication_time=issued.isoformat() if issued else None, publication_time_known=bool(issued),
                    available_when_posted=bool(issued and posted and issued <= posted),
                    measurement=typ, value=_num(r.get("magf")), units=r.get("unit"),
                    quality_flags={"report_source": r.get("source"), "wfo": r.get("wfo"),
                                   "qualifier": r.get("qualifier"), "city": r.get("city"), "state": r.get("st")},
                    quality=1.0 if str(r.get("qualifier") or "").upper() != "E" else 0.85,
                    distance_km=round(dist, 2), time_offset_hours=offset))
            day += timedelta(days=1)
        return out


class NasaPowerAdapter(EvidenceAdapter):
    """NASA POWER daily meteorology (MERRA-2 based). Reanalysis like ERA5, so
    it shares the ``weather_reanalysis`` independence group and is not counted
    as an independent confirmation of Open-Meteo."""

    name = "NASA POWER daily meteorology"
    product_id = "POWER Daily API: PRECTOTCORR, WS10M_MAX, T2M_MAX (MERRA-2)"
    reference = "https://power.larc.nasa.gov/api/temporal/daily/point"
    independence_group = "weather_reanalysis"
    categories = ("flood", "hydrology", "severe_weather", "drought")
    spatial_resolution_m = 55000.0
    probe_url = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters=PRECTOTCORR&community=RE"
                 "&longitude=-74&latitude=40.5&start=20250101&end=20250101&format=JSON")
    limitations = ("Gridded reanalysis (0.5 x 0.625 degrees): local extremes are smoothed out.",
                   "Daily values use local solar time; available with a delay of several days.")
    live = True
    FILL = -999.0
    GRID = 0.25

    def __init__(self, cache_dir=None):
        self.cache = http_utils.DiskCache(cache_dir or paths.CACHE / "nasa_power")

    def fetch(self, claim, session=None):
        coords, window = _coords(claim), claim_window(claim, 1)
        if not coords or not window:
            return []
        lat, lon = (round(c / self.GRID) * self.GRID for c in coords)
        params = {"parameters": "PRECTOTCORR,WS10M_MAX,T2M_MAX", "community": "RE", "longitude": lon,
                  "latitude": lat, "start": window[0].strftime("%Y%m%d"), "end": window[1].strftime("%Y%m%d"),
                  "format": "JSON"}
        data = self.cache.get(self.reference, params, ttl_seconds=10 ** 10)
        if data is None:
            try:
                data = http_utils.get_json(self.reference, params=params, headers=USER_AGENT, session=session,
                                           timeout=60)
            except http_utils.SourceError:
                return []
            self.cache.put(self.reference, params, data)
        series = (data.get("properties") or {}).get("parameter") or {}
        subtype = wth._claim_subtype(claim.get("text") or claim.get("original_claim") or "")
        cat = claim.get("category")
        specs = (("PRECTOTCORR", "mm/day", wth.HEAVY_RAIN_MM, 1.0, ("rain", "general")),
                 ("WS10M_MAX", "m/s", wth.GALE_STORM_KMH / 3.6, 1.0, ("wind", "general")))
        out = []
        for key, units, threshold, _, subtypes in specs:
            values = {d: v for d, v in (series.get(key) or {}).items() if v is not None and v != self.FILL}
            if not values:
                continue
            day, peak = max(values.items(), key=lambda kv: kv[1])
            if peak < threshold:
                relation = "neutral"
            elif cat == "severe_weather" and subtype in subtypes:
                relation = "supports"
            else:
                relation = "context"
            out.append(self._record(
                relation, f"daily {key} maximum over the claim window at the claimed place", family="merra2",
                observation_id=_oid("power", key, lat, lon, day),
                observation_time=f"{day[:4]}-{day[4:6]}-{day[6:]}", retrieved_at=_now(), latitude=lat, longitude=lon,
                measurement=key, value=float(peak), units=units, quality=0.7,
                quality_flags={"threshold": round(threshold, 2), "window": [params["start"], params["end"]]},
                temporal_coverage=(str(window[0]), str(window[1]))))
        return out


# ----------------------------------------------------------------- blocked
class AirNowAdapter(EvidenceAdapter):
    """EPA AirNow historical observations. Implemented against the documented
    endpoint but never exercised: the project has no AIRNOW_API_KEY."""

    name = "EPA AirNow observations"
    product_id = "AirNow historical observations by lat/long"
    reference = "https://www.airnowapi.org/aq/observation/latLong/historical/"
    independence_group = "air_quality_monitor"
    categories = ("air_quality",)
    requires_env = ("AIRNOW_API_KEY",)
    limitations = ("Preliminary, not regulatory-grade data.", "United States, Canada and Mexico only.",
                   "Untested in this project: no API key was available.")
    live = True

    def fetch(self, claim, session=None):
        coords, d0 = _coords(claim), _day(claim.get("event_date"))
        if not self.available()[0] or not coords or not d0:
            return []
        params = {"format": "application/json", "latitude": coords[0], "longitude": coords[1],
                  "date": f"{d0.isoformat()}T00-0000", "distance": 50, "API_KEY": os.environ["AIRNOW_API_KEY"]}
        try:
            rows = http_utils.get_json(self.reference, params=params, headers=USER_AGENT, session=session)
        except http_utils.SourceError:
            return []
        out = []
        for r in rows or []:
            aqi = _num(r.get("AQI"))
            if aqi is None:
                continue
            lat, lon = _num(r.get("Latitude")), _num(r.get("Longitude"))
            out.append(self._record(
                "supports" if aqi > 100 else "neutral", "air quality index at the nearest reporting area",
                family="airnow", observation_id=_oid("airnow", r.get("ReportingArea"), r.get("DateObserved"),
                                                     r.get("ParameterName")),
                observation_time=str(r.get("DateObserved") or "").strip(), retrieved_at=_now(), latitude=lat,
                longitude=lon, measurement=f"AQI {r.get('ParameterName')}", value=aqi, units="AQI",
                quality_flags={"category": (r.get("Category") or {}).get("Name"), "area": r.get("ReportingArea")},
                distance_km=round(geodesic_km(coords[0], coords[1], lat, lon), 2) if lat is not None else None))
        return out


class EpaAqsAdapter(EvidenceAdapter):
    name = "EPA Air Quality System"
    product_id = "AQS Data Mart API"
    reference = "https://aqs.epa.gov/data/api/"
    independence_group = "air_quality_monitor"
    categories = ("air_quality",)
    requires_env = ("AQS_EMAIL", "AQS_KEY")
    limitations = ("Not implemented: registration required; validated data lag the event by months.",)


class OperaDswxAdapter(EvidenceAdapter):
    name = "NASA OPERA DSWx surface water extent"
    product_id = "OPERA_L3_DSWX-S1 / DSWX-HLS"
    reference = "https://cmr.earthdata.nasa.gov/search/"
    independence_group = "satellite_surface_water"
    categories = ("flood",)
    requires_env = ("EARTHDATA_TOKEN",)
    limitations = ("Not implemented: granule download needs a NASA Earthdata login and raster tooling "
                   "(rasterio) that is not installed.",)


class DroughtMonitorAdapter(EvidenceAdapter):
    name = "US Drought Monitor"
    product_id = "USDM weekly categories"
    reference = "https://usdmdataservices.unl.edu/api/"
    independence_group = "drought_index"
    categories = ("drought",)
    limitations = ("Not implemented: the collected corpus contains no drought-category claims to verify.",)

    def available(self):
        return False, "not implemented (no drought claims in the corpus)"


STORED_ADAPTERS = (FirmsAdapter, UsgsWaterAdapter, FloodNetAdapter, OpenMeteoAdapter)
LIVE_ADAPTERS = (StormReportAdapter, NasaPowerAdapter)
BLOCKED_ADAPTERS = (AirNowAdapter, EpaAqsAdapter, OperaDswxAdapter, DroughtMonitorAdapter)


def all_adapters():
    return [cls() for cls in STORED_ADAPTERS + LIVE_ADAPTERS + BLOCKED_ADAPTERS]


def stored_records(rec, det_store=None, floodnet=None):
    """Every stored observation attached to one pipeline record."""
    out = []
    for cls in STORED_ADAPTERS:
        out += cls().from_record(rec, det_store=det_store, floodnet=floodnet)
    return out


def source_status(offline=False):
    """One row per evidence source: implemented / connected / blocked, measured now."""
    rows = []
    for a in all_adapters():
        ok, reason = a.available()
        implemented = type(a).fetch is not EvidenceAdapter.fetch or type(a).from_record is not EvidenceAdapter.from_record
        row = {"source": a.name, "product": a.product_id, "independence_group": a.independence_group,
               "categories": ", ".join(a.categories), "implemented": implemented,
               "credentials": ", ".join(a.requires_env) or "none", "credentials_set": ok, "note": reason}
        if not implemented:
            row["state"] = "not implemented"
        elif not ok:
            row["state"] = "blocked"
        elif offline:
            row["state"] = "not probed (offline)"
        else:
            probe = a.probe()
            row["state"] = probe["state"]
            row["note"] = probe.get("detail", "")
            row["latency_ms"] = probe.get("ms")
        rows.append(row)
    return rows


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(paths.ROOT / ".env")
    print(json.dumps(source_status(), indent=2))
