"""What-if verification: move a claim in space or time, or change the matching
window, and recompute the outcome from the same observations.

Used by the dashboard's claim investigation page and by the tests. Two rules
keep the demonstration honest:

* Observations retrieved for the original place and date say nothing about a
  place or date outside the area and days that were queried. Beyond that
  coverage the result is SOURCE_UNAVAILABLE until new observations are
  retrieved for the modified place and date (``query_firms``).
* Observations without coordinates (for example a gauge assessment) are
  dropped as soon as the claim is moved, because their distance to the new
  point is unknown.
"""
import math
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import evidence_adapters as ea
import evidence_fusion as ef
import verification_outcomes as vo
import verify

CACHED_BOX_KM = 25.0      # stored FIRMS responses cover about +/-0.25 degrees around the claim
CACHED_DAYS = 1           # and the day before / after the claim date
KM_PER_DEG_LAT = 111.32


def move(lat, lon, north_km=0.0, east_km=0.0):
    new_lat = max(-89.9, min(89.9, lat + north_km / KM_PER_DEG_LAT))
    new_lon = lon + east_km / (KM_PER_DEG_LAT * max(0.05, math.cos(math.radians(lat))))
    return new_lat, ((new_lon + 180) % 360) - 180


def within_cached_coverage(north_km, east_km, shift_days):
    return math.hypot(north_km, east_km) <= CACHED_BOX_KM and abs(shift_days) <= CACHED_DAYS


def relocate(records, lat, lon, shift_days, cfg, moved):
    """Distances and time offsets of ``records`` relative to the modified claim."""
    out, dropped = [], 0
    for r in records:
        if r.latitude is None or r.longitude is None:
            if moved:
                dropped += 1
                continue
            out.append(r)
            continue
        dist = verify.haversine(lat, lon, float(r.latitude), float(r.longitude))
        offset = None if r.time_offset_hours is None else r.time_offset_hours - 24.0 * shift_days
        g = cfg["groups"].get(r.independence_group, {})
        inside = dist <= g.get("radius_km", 25.0) and (offset is None or abs(offset) <= g.get("hours", 48.0))
        relation = r.relation if inside or r.relation == "neutral" else "neutral"
        out.append(replace(r, distance_km=round(dist, 2), time_offset_hours=offset, relation=relation))
    return out, dropped


def assess(rec, records, north_km=0.0, east_km=0.0, shift_days=0, radius_km=None, hours=None, cfg=None,
           context=None, fresh_records=None):
    """Outcome for the modified claim.

    ``fresh_records``: observations retrieved for the modified place and date
    (replaces the cached satellite records and lifts the coverage limit)."""
    cfg = cfg or ef.load_config()
    base = cfg["groups"][vo.SATELLITE_GROUP]
    radius_km = float(radius_km if radius_km is not None else base["radius_km"])
    hours = float(hours if hours is not None else base["hours"])
    moved = bool(north_km or east_km or shift_days)
    if rec.get("latitude") in (None, ""):
        res = vo.assess(rec, records, cfg, context, radius_km=radius_km, hours=hours)
        return {**res, "modified": False, "coverage": "claim has no resolved place; it cannot be moved",
                "records_used": len(records), "records_dropped": 0, "claim": rec, "records": records}
    lat, lon = move(float(rec["latitude"]), float(rec["longitude"]), north_km, east_km)
    new_rec = dict(rec, latitude=lat, longitude=lon)
    if rec.get("event_date") and shift_days:
        new_rec["event_date"] = (date.fromisoformat(str(rec["event_date"])[:10]) + timedelta(days=shift_days)).isoformat()
    covered = within_cached_coverage(north_km, east_km, shift_days)
    wcfg = vo.config_for(cfg, radius_km, hours)
    if fresh_records is not None:
        used, dropped, coverage = list(fresh_records), len(records), "observations retrieved for the modified place and date"
    elif covered:
        used, dropped = relocate(records, lat, lon, shift_days, wcfg, moved)
        coverage = "cached observations cover the modified place and date" if moved else "original place and date"
    else:
        used, dropped = [], len(records)
        coverage = ("outside the area or days for which observations were retrieved; "
                    "new observations are needed for this place and date")
        new_rec["evidence"] = {**(rec.get("evidence") or {}), "viirs_status": "not_retrieved",
                               "modis_status": "not_retrieved", "source_status": "not_retrieved"}
    res = vo.assess(new_rec, used, cfg, context, radius_km=radius_km, hours=hours)
    return {**res, "modified": moved, "coverage": coverage, "records_used": len(used), "records_dropped": dropped,
            "claim": new_rec, "records": vo.apply_thresholds(used, radius_km, hours)}


def query_firms(rec, north_km=0.0, east_km=0.0, shift_days=0, fetcher=None, availability=None):
    """Retrieve FIRMS detections for the modified place and date.
    Returns (records, statuses); records is None when nothing could be retrieved."""
    import firms
    import firms_controls as fc
    import satellite_verification as sv
    lat, lon = move(float(rec["latitude"]), float(rec["longitude"]), north_km, east_km)
    claim_dt = sv.parse_claim_time(rec.get("published_at")) or datetime.fromisoformat(
        str(rec["event_date"])[:10]).replace(tzinfo=timezone.utc)
    claim_dt += timedelta(days=shift_days)
    availability = availability if availability is not None else firms.data_availability()
    if not availability:
        return None, {"error": "FIRMS availability table could not be retrieved (key or network)"}
    fetcher = fetcher or fc.Fetcher()
    start = (claim_dt.date() - timedelta(days=sv.WINDOW_DAYS_BEFORE)).isoformat()
    day = claim_dt.date().isoformat()
    statuses, det_store, evidence = {}, {}, {}
    for sensor in sv.SENSORS:
        source = firms.choose_sensor_source(day, sensor, availability=availability)
        if not sv._in_range(day, availability, source):
            statuses[sensor] = "no_coverage"
            evidence[f"{sensor.lower()}_status"] = "no_coverage"
            continue
        dets, status, _ = fetcher.get(lat, lon, start, source)
        statuses[sensor] = status
        evidence.update({f"{sensor.lower()}_status": status, f"{sensor.lower()}_source": source})
        if status == "ok":
            det_store[sensor] = sv.annotate_detections(lat, lon, claim_dt, dets)
    pid = str(rec.get("claim_id"))
    probe = dict(rec, category="wildfire", evidence=evidence, published_at=claim_dt.isoformat(),
                 processed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    records = ea.FirmsAdapter().from_record(probe, det_store={pid: det_store})
    ok = any(s == "ok" for s in statuses.values())
    return (records if ok else None), {**statuses, "evidence": evidence}
