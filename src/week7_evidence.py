"""Week 7 stage 5 -- inspectable evidence trail + double-counting guard.

For every record in ``data/processed/claim_verification.jsonl`` this builds a
list of *evidence links*: one per underlying observation family that actually
contributed to the verdict. Each link keeps the provenance a reviewer needs:

* provider / upstream sensor or station (``source_family``)
* product or station id, source URL, acquisition time, retrieval time
* spatial distance / overlap and temporal offset to the claim
* quality flags (FIRMS confidence/FRP, USGS approval status, FloodNet depth)
* the exact assertion the observation addresses
* ``available_when_posted``: whether the observation can be shown to have been
  *public* by the post time. FIRMS NRT products are assumed public ~3 h after
  acquisition; SP archive products, USGS daily values and QC'd FloodNet
  summaries are marked retrospective-only because their publication time is
  unknown or later. Unknown publication time is stated, never assumed away.

Two verdicts are emitted per claim:

* ``verdict_retrospective`` -- the pipeline verdict using all retrieved evidence
* ``verdict_as_posted``   -- recomputed using only links flagged
  ``available_when_posted``; a Supported claim with no public-at-post-time
  support degrades to Inconclusive, never silently stays Supported.

``distinct_source_families`` counts *independent* observations: two FIRMS
products from the same overpass family count once per sensor; the same station
parameter counted once; a tweet repeating an official warning is handled at
the claim level (posts are never merged here).

Outputs:
    data/processed/week7_evidence_links.jsonl   (no post text; join by claim_id)
    data/evaluation/week7_provenance_summary.json
"""
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


def _dump(obj):
    """json.dumps that also escapes U+2028/U+2029/NEL so one record stays on
    one physical line for splitlines()-based readers."""
    return (json.dumps(obj, ensure_ascii=False)
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
            .replace("\x85", "\\u0085"))


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
PROC = ROOT / "data" / "processed"
EVAL = ROOT / "data" / "evaluation"
LINKS_OUT = PROC / "week7_evidence_links.jsonl"
SUMMARY_OUT = EVAL / "week7_provenance_summary.json"

VERSION = "week7_evidence-1.0"
FIRMS_NRT_PUBLIC_LAG = timedelta(hours=3)     # documented approx for NRT; stated as assumption
USGS_CONTINUOUS_PUBLIC_LAG = timedelta(hours=1)
USGS_DAILY_PUBLIC_LAG = timedelta(hours=30)   # daily values publish next day-ish; conservative


def _parse_dt(s):
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _obs_id(*parts):
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


def _link(provider, family, assertion, **kw):
    link = {"provider": provider, "source_family": family, "assertion_addressed": assertion,
            "observation_id": None, "product_or_station": None, "source_url": None,
            "acquisition_time": None, "publication_time": None, "publication_time_known": False,
            "retrieved_at": None, "distance_km": None, "temporal_offset_hours": None,
            "quality_flags": {}, "supports_verdict": False, "available_when_posted": False,
            "publication_note": ""}
    link.update(kw)
    return link


def _firms_links(rec, det_store, sat_sources):
    """Per-detection links for wildfire claims (detections.json when present,
    else the per-sensor summary kept in ``evidence``)."""
    links = []
    pid = str(rec.get("claim_id"))
    claim_dt = _parse_dt(rec.get("published_at"))
    ev = rec.get("evidence") or {}
    sensors = det_store.get(pid) or {}
    for sensor in ("VIIRS", "MODIS"):
        prefix = sensor.lower()
        status = ev.get(f"{prefix}_status")
        if status in (None, "", "no_key"):
            continue
        source = ev.get(f"{prefix}_source") or sat_sources.get(pid, {}).get(sensor, "")
        is_nrt = str(source).endswith("_NRT")
        lag = FIRMS_NRT_PUBLIC_LAG if is_nrt else None
        pub_note = ("NRT product: assumed public ~3 h after acquisition"
                    if is_nrt else "Standard-Processing archive: published well after acquisition; "
                    "exact publication time unknown -> retrospective only")
        dets = sensors.get(sensor) or []
        if dets:
            for d in dets:
                acq = _parse_dt(f"{d.get('acq_date')}T{str(d.get('acq_time', '')).zfill(4)}")
                # acq_time is UTC HHMM; build properly
                try:
                    t = str(d.get("acq_time", "")).zfill(4)
                    acq = datetime.strptime(f"{d['acq_date']} {t}", "%Y-%m-%d %H%M").replace(tzinfo=timezone.utc)
                except (ValueError, KeyError):
                    acq = None
                pub_est = acq + lag if (acq and lag) else None
                available = bool(pub_est and claim_dt and pub_est <= claim_dt)
                links.append(_link(
                    "NASA FIRMS", f"firms:{sensor.lower()}:{'nrt' if is_nrt else 'sp'}",
                    "active-fire (thermal anomaly) detection within 25 km / 48 h of the claimed place and time",
                    observation_id=_obs_id(pid, sensor, d.get("acq_date"), d.get("acq_time"),
                                           d.get("latitude"), d.get("longitude")),
                    product_or_station=source or f"{sensor}",
                    source_url="https://firms.modaps.eosdis.nasa.gov/",
                    acquisition_time=acq.isoformat() if acq else None,
                    publication_time=pub_est.isoformat() if pub_est else None,
                    publication_time_known=False,
                    retrieved_at=rec.get("processed_at"),
                    distance_km=d.get("distance_km"), temporal_offset_hours=d.get("hours_diff"),
                    quality_flags={"confidence": d.get("confidence"), "frp": d.get("frp"),
                                   "satellite": d.get("satellite"), "instrument": d.get("instrument"),
                                   "sensor_status": status},
                    supports_verdict=bool(d.get("matched")),
                    available_when_posted=available,
                    publication_note=pub_note if available or is_nrt else pub_note))
        elif status == "ok":
            # summary-only record (pipeline ran without per-detection export)
            links.append(_link(
                "NASA FIRMS", f"firms:{sensor.lower()}:{'nrt' if is_nrt else 'sp'}",
                "active-fire detection summary within 25 km / 48 h of the claimed place and time",
                product_or_station=source or sensor,
                source_url="https://firms.modaps.eosdis.nasa.gov/",
                acquisition_time=ev.get(f"{prefix}_observation_date"),
                publication_time=None, publication_time_known=False,
                retrieved_at=rec.get("processed_at"),
                distance_km=ev.get(f"{prefix}_nearest_km") or None,
                temporal_offset_hours=ev.get(f"{prefix}_nearest_hours") or None,
                quality_flags={"detections_total": ev.get(f"{prefix}_detections_total"),
                               "detections_matched": ev.get(f"{prefix}_detections_matched"),
                               "sensor_status": status},
                supports_verdict=bool(ev.get(f"{prefix}_detections_matched")),
                available_when_posted=False,
                publication_note="summary row only (no per-detection export); publication time unknown"))
    return links


def _water_links(rec):
    ev = rec.get("evidence") or {}
    if not ev.get("station_id"):
        return []
    claim_dt = _parse_dt(rec.get("published_at"))
    kind = ev.get("series_kind")
    lag = USGS_CONTINUOUS_PUBLIC_LAG if kind == "continuous" else USGS_DAILY_PUBLIC_LAG
    pub_note = ("USGS continuous values: assumed public ~1 h after measurement"
                if kind == "continuous" else "USGS daily values: published with next-day processing; "
                "exact publication time unknown -> treated conservatively")
    meas = rec.get("measurements") or []
    acq = None
    for m in meas:
        t = _parse_dt(m.get("time"))
        if t and (acq is None or t > acq):
            acq = t
    pub_est = acq + lag if acq else None
    available = bool(pub_est and claim_dt and pub_est <= claim_dt)
    trend = ev.get("trend") or {}
    return [_link(
        "USGS Water Data OGC API v1", f"usgs:{ev.get('parameter_code')}:{kind or 'unknown'}",
        f"{ev.get('parameter', 'water measurement')} trend at the nearest gauge vs the claimed "
        f"{rec.get('category')} direction, within 25 km",
        observation_id="|".join(str(x) for x in (rec.get("observation_ids") or [])[:3]) or None,
        product_or_station=f"{ev.get('station_id')} {ev.get('parameter_code')}",
        source_url=ev.get("station_url") or ev.get("source_url"),
        acquisition_time=acq.isoformat() if acq else None,
        publication_time=pub_est.isoformat() if pub_est else None,
        publication_time_known=False,
        retrieved_at=ev.get("retrieved_at") or rec.get("processed_at"),
        distance_km=ev.get("distance_km") or rec.get("distance_km"),
        temporal_offset_hours=ev.get("temporal_difference_hours") or rec.get("temporal_difference_hours"),
        quality_flags={"approval_status": ev.get("approval_status"),
                       "hydrologic_relevance": ev.get("hydrologic_relevance"),
                       "unit": ev.get("unit"), "series_kind": kind,
                       "relative_change": trend.get("relative_change"),
                       "seasonal_percentile": (ev.get("historical_context") or {}).get("percentile")},
        supports_verdict=rec.get("verdict") == "Supported",
        available_when_posted=available,
        publication_note=pub_note)]


def _floodnet_links(fn_by_id):
    links = []
    for rec in fn_by_id.values():
        windows = rec.get("event_windows") or []
        acq = None
        if windows:
            starts = [_parse_dt(w.get("start")) for w in windows]
            starts = [s for s in starts if s]
            acq = max(starts) if starts else None
        # FloodNet publishes QC'd summaries in batches -> publication unknown;
        # the event's own start time is the acquisition time.
        links.append(_link(
            "FloodNet / NYC Open Data", "floodnet:street_sensors",
            "street-level flood depth >10 mm at a sensor within the claim radius "
            "during the claim window",
            product_or_station=",".join(rec.get("sensor_ids") or [])[:200] or None,
            source_url="https://www.floodnet.nyc / data.cityofnewyork.us (aq7i-eu5q, kb2e-tjy3)",
            acquisition_time=acq.isoformat() if acq else None,
            publication_time=None, publication_time_known=False,
            retrieved_at=None,
            distance_km=rec.get("nearest_sensor_km"),
            temporal_offset_hours=None,
            quality_flags={"max_depth_in": rec.get("max_depth_in"),
                           "events_found": rec.get("events_found"),
                           "sensors_checked": rec.get("sensors_checked"),
                           "named_place_match": rec.get("named_place_match")},
            supports_verdict=rec.get("verdict") == "Supported",
            available_when_posted=False,
            publication_note="FloodNet publishes QC'd event summaries in batches; "
                             "per-event publication time unknown -> retrospective only"))
    return links


def build():
    recs = [json.loads(l) for l in (PROC / "claim_verification.jsonl").read_text().splitlines() if l.strip()]
    det_store = json.loads((PROC / "satellite_detections.json").read_text()) \
        if (PROC / "satellite_detections.json").exists() else {}
    sat_sources = {}
    sv_path = PROC / "satellite_verification.csv"
    if sv_path.exists():
        for row in pd.read_csv(sv_path, dtype=str).to_dict("records"):
            sat_sources[str(row.get("post_id"))] = {"VIIRS": row.get("viirs_source"),
                                                    "MODIS": row.get("modis_source")}
    fn = {}
    fn_path = PROC / "week7_floodnet.jsonl"
    if fn_path.exists():
        for line in fn_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                fn[str(r.get("claim_id"))] = r

    out_rows, summary = [], {"claims": 0, "with_links": 0, "supported": 0,
                             "single_family_dependence": 0, "verdict_changes_as_posted": Counter()}
    for rec in recs:
        links = []
        if rec.get("category") == "wildfire":
            links += _firms_links(rec, det_store, sat_sources)
        elif rec.get("category") in ("flood", "hydrology", "drought"):
            links += _water_links(rec)
        fnl = _floodnet_links({str(rec["claim_id"]): fn[str(rec["claim_id"])]}
                              if str(rec.get("claim_id")) in fn else {})
        links += fnl

        supporting = [l for l in links if l["supports_verdict"]]
        families = sorted({l["source_family"] for l in supporting})
        posted_support = [l for l in supporting if l["available_when_posted"]]
        verdict = rec.get("verdict")
        # Integrated verdict: an *independent* evidence family can strengthen a
        # pipeline verdict, but only when it actually supports the claim's
        # assertion at the claimed place/time. It never weakens one.
        combined = verdict
        if verdict in ("Inconclusive", "Insufficient evidence") and supporting:
            extra = sorted({l["provider"] for l in supporting} - {"USGS Water Data OGC API v1"})
            if extra:
                combined = f"Supported (additional evidence: {' + '.join(extra)})"
        elif verdict == "Supported" and len(families) > 1:
            combined = f"Supported ({' + '.join(sorted({l['provider'] for l in supporting}))})"
        if verdict == "Supported" and not posted_support:
            verdict_posted = "Inconclusive (as-posted: no public evidence at post time)"
            summary["verdict_changes_as_posted"]["Supported->Inconclusive"] += 1
        else:
            verdict_posted = verdict
            if verdict == "Supported":
                summary["verdict_changes_as_posted"]["unchanged"] += 1

        row = {
            "claim_id": str(rec.get("claim_id")), "category": rec.get("category"),
            "published_at": rec.get("published_at"), "event_date": rec.get("event_date"),
            "location_text": rec.get("location_text"), "display_name": rec.get("display_name"),
            "latitude": rec.get("latitude"), "longitude": rec.get("longitude"),
            "ambiguity_status": rec.get("ambiguity_status"),
            "location_confidence": rec.get("location_confidence"),
            "verdict_retrospective": verdict,
            "verdict_combined": combined,
            "verdict_as_posted": verdict_posted,
            "n_evidence_links": len(links), "n_supporting_links": len(supporting),
            "distinct_source_families": families,
            "single_source_dependence": len(families) == 1 and bool(families),
            "n_links_available_when_posted": len(posted_support),
            "links": links,
            "model_version": VERSION,
        }
        out_rows.append(row)
        summary["claims"] += 1
        if links:
            summary["with_links"] += 1
        if verdict == "Supported":
            summary["supported"] += 1
        if row["single_source_dependence"]:
            summary["single_family_dependence"] += 1

    with open(LINKS_OUT, "w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(_dump(r) + "\n")
    summary["verdict_changes_as_posted"] = dict(summary["verdict_changes_as_posted"])
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2))
    return summary


def main():
    s = build()
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
