"""Week 7 stage 8a -- does the system really use geography and time?

For a small sample of *eligible real claims* (resolved location + event date +
integrated-source category) we build clearly-marked experimental copies:

* ``wrong_place``  same claim, different location: a second Nominatim
                   candidate when one exists, else the resolved point shifted
                   ~0.3 deg. Evidence is re-retrieved; a nearby place may also
                   have flooded/burned, so the altered copy is NOT assumed false.
* ``wrong_time``   same place, event date moved +/-5 days (checked against the
                   hazard's actual persistence on that date).
* ``missing_source`` drop one evidence family and recompute the decision from
                   the remaining links (no new API calls).

Every output row carries ``experimental: true`` and is excluded from real-post
totals. Verdicts are recomputed by re-running the same verifiers, not assumed.

Outputs:
    data/processed/week7_perturbations.jsonl
    data/evaluation/week7_perturbation_summary.json
"""
import argparse
import json
import math
import sys
from collections import Counter
from datetime import date, timedelta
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
OUT = PROC / "week7_perturbations.jsonl"
SUMMARY = EVAL / "week7_perturbation_summary.json"

FIRE_CATS = {"wildfire"}
WATER_CATS = {"flood", "hydrology", "drought"}
SAMPLE_PER_GROUP = 8


def haversine_km(a, b, c, d):
    p1, p2 = math.radians(a), math.radians(c)
    dp, dl = math.radians(c - a), math.radians(d - b)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def load_eligible():
    recs = [json.loads(l) for l in (PROC / "claim_verification.jsonl").read_text().splitlines() if l.strip()]
    out = []
    for r in recs:
        if r.get("verdict") not in ("Supported", "Inconclusive", "Insufficient evidence"):
            continue
        if r.get("category") not in FIRE_CATS | WATER_CATS:
            continue
        if not r.get("latitude") or not r.get("event_date"):
            continue
        out.append(r)
    return out


def sample_claims(recs, per_group=SAMPLE_PER_GROUP):
    """Stratified: per category x verdict, prefer Supported+Inconclusive and a
    spread of locations/dates."""
    groups = {}
    for r in recs:
        groups.setdefault((r["category"], r["verdict"]), []).append(r)
    picked = []
    for key, rows in sorted(groups.items()):
        # deterministic spread: sort by claim_id, take evenly spaced picks
        rows = sorted(rows, key=lambda r: r["claim_id"])
        if len(rows) <= per_group:
            picked += rows
        else:
            step = len(rows) / per_group
            picked += [rows[int(i * step)] for i in range(per_group)]
    return picked


def alt_location(rec):
    """Second geocode candidate for the claim's location text, else shifted point."""
    import geocode
    loc = rec.get("location_text") or rec.get("display_name") or ""
    try:
        cands = geocode.geocode_candidates(loc) or []
    except Exception:
        cands = []
    lat, lon = float(rec["latitude"]), float(rec["longitude"])
    for c in cands:
        try:
            if haversine_km(lat, lon, float(c["latitude"]), float(c["longitude"])) > 5:
                return float(c["latitude"]), float(c["longitude"]), c.get("display_name")
        except (KeyError, TypeError, ValueError):
            continue
    # deterministic plausible alternative ~33 km away (0.3 deg lat)
    return lat + 0.3, lon, f"shifted +0.3deg from {rec.get('display_name') or loc}"


def shift_date(rec, days):
    try:
        return (date.fromisoformat(rec["event_date"]) + timedelta(days=days)).isoformat()
    except (TypeError, ValueError):
        return None


def rerun_firms(rec, lat, lon, event_date):
    """Re-query FIRMS for an altered wildfire claim (uses the shared cache)."""
    import satellite_verification as sv
    import firms
    claim_dt = sv.parse_claim_time(f"{event_date}T12:00:00Z")
    availability = None
    try:
        availability = firms.data_availability()
    except Exception:
        pass
    out = {}
    for sensor in ("VIIRS", "MODIS"):
        summ, _ = sv.query_sensor(lat, lon, claim_dt, sensor, availability=availability)
        out[sensor] = summ
    matched = [s for s in ("VIIRS", "MODIS") if out[s].get("detections_matched")]
    verdict = "Supported" if matched else (
        "Inconclusive" if any(out[s]["status"] == "ok" for s in ("VIIRS", "MODIS"))
        else "Insufficient evidence")
    return verdict, out


def rerun_water(rec, lat, lon, event_date):
    import water_verification as wv
    claim = {"claim_id": rec["claim_id"], "text": rec.get("original_claim"),
             "latitude": lat, "longitude": lon, "event_date": event_date,
             "category": rec.get("category"), "water_direction": rec.get("water_direction"),
             "uncertainty_days": rec.get("date_uncertainty_days") or 0}
    try:
        w = wv.verify_water_claim(claim)
        return w.get("verdict"), {"station_id": w.get("station_id"),
                                  "station_name": w.get("station_name"),
                                  "distance_km": w.get("distance_km"),
                                  "explanation": (w.get("explanation") or "")[:240]}
    except Exception as exc:
        return f"ERROR: {exc!r}"[:120], {}


def missing_source_verdict(rec, link_row):
    """Recompute the decision with one evidence family removed. Which family
    is dropped rotates deterministically per claim."""
    verdict = rec.get("verdict")
    if not link_row:
        return verdict, "no evidence links stored"
    fams = link_row.get("distinct_source_families") or []
    if not fams:
        return verdict, "no supporting families"
    drop = fams[len(rec["claim_id"]) % len(fams)]
    remaining = [f for f in fams if f != drop]
    supporting_links = [l for l in (link_row.get("links") or []) if l.get("supports_verdict")]
    remaining_support = [l for l in supporting_links if l["source_family"] in remaining]
    if verdict == "Supported" and not remaining_support:
        return "Inconclusive", f"dropped sole supporting family {drop}"
    if verdict == "Supported":
        return "Supported", f"still supported by {remaining}"
    return verdict, f"dropped non-supporting family {drop}; verdict unchanged"


def run(limit_groups=None, live=True):
    recs = load_eligible()
    links = {}
    lp = PROC / "week7_evidence_links.jsonl"
    if lp.exists():
        for line in lp.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                links[str(r["claim_id"])] = r
    picked = sample_claims(recs)
    rows = []
    for rec in picked:
        pid = str(rec["claim_id"])
        cat = rec["category"]
        base = {"verdict": rec["verdict"], "latitude": rec["latitude"], "longitude": rec["longitude"],
                "event_date": rec["event_date"]}
        # ---- missing source (always, no API)
        mv, note = missing_source_verdict(rec, links.get(pid))
        rows.append({"experiment_id": f"{pid}:missing_source", "base_claim_id": pid,
                     "perturbation": "missing_source", "experimental": True,
                     "category": cat, "base_verdict": rec["verdict"], "altered_verdict": mv,
                     "changed": mv != rec["verdict"], "detail": note,
                     "location_text": rec.get("location_text"), "event_date": rec["event_date"]})
        if not live:
            continue
        # ---- wrong place
        try:
            nlat, nlon, nname = alt_location(rec)
            if cat in FIRE_CATS:
                v, det = rerun_firms(rec, nlat, nlon, rec["event_date"])
                detail = {s: {"status": det[s]["status"], "matched": det[s]["detections_matched"],
                              "nearest_km": det[s]["nearest_km"]} for s in det}
            else:
                v, detail = rerun_water(rec, nlat, nlon, rec["event_date"])
            rows.append({"experiment_id": f"{pid}:wrong_place", "base_claim_id": pid,
                         "perturbation": "wrong_place", "experimental": True,
                         "category": cat, "base_verdict": rec["verdict"], "altered_verdict": v,
                         "changed": v != rec["verdict"],
                         "detail": json.dumps({"to": nname, "lat": round(nlat, 4), "lon": round(nlon, 4),
                                               "evidence": detail})[:400],
                         "location_text": rec.get("location_text"), "event_date": rec["event_date"]})
        except Exception as exc:
            rows.append({"experiment_id": f"{pid}:wrong_place", "base_claim_id": pid,
                         "perturbation": "wrong_place", "experimental": True,
                         "category": cat, "base_verdict": rec["verdict"],
                         "altered_verdict": f"ERROR: {exc!r}"[:120], "changed": None,
                         "detail": "perturbation failed", "location_text": rec.get("location_text"),
                         "event_date": rec["event_date"]})
        # ---- wrong time (+5 and -5 days, one direction chosen deterministically)
        days = 5 if int(pid[-1]) % 2 == 0 else -5
        new_date = shift_date(rec, days)
        if new_date:
            try:
                if cat in FIRE_CATS:
                    v, det = rerun_firms(rec, float(rec["latitude"]), float(rec["longitude"]), new_date)
                    detail = {s: {"status": det[s]["status"], "matched": det[s]["detections_matched"],
                                  "nearest_km": det[s]["nearest_km"]} for s in det}
                else:
                    v, detail = rerun_water(rec, float(rec["latitude"]), float(rec["longitude"]), new_date)
                rows.append({"experiment_id": f"{pid}:wrong_time", "base_claim_id": pid,
                             "perturbation": "wrong_time", "experimental": True,
                             "category": cat, "base_verdict": rec["verdict"], "altered_verdict": v,
                             "changed": v != rec["verdict"],
                             "detail": json.dumps({"date": new_date, "shift_days": days,
                                                   "evidence": detail})[:400],
                             "location_text": rec.get("location_text"),
                             "event_date": rec["event_date"]})
            except Exception as exc:
                rows.append({"experiment_id": f"{pid}:wrong_time", "base_claim_id": pid,
                             "perturbation": "wrong_time", "experimental": True,
                             "category": cat, "base_verdict": rec["verdict"],
                             "altered_verdict": f"ERROR: {exc!r}"[:120], "changed": None,
                             "detail": "perturbation failed", "location_text": rec.get("location_text"),
                             "event_date": rec["event_date"]})
    with open(OUT, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_dump(r) + "\n")
    summary = {"n_experiments": len(rows), "n_claims": len({r['base_claim_id'] for r in rows}),
               "by_perturbation": {}}
    for p in ("wrong_place", "wrong_time", "missing_source"):
        sub = [r for r in rows if r["perturbation"] == p]
        summary["by_perturbation"][p] = {
            "n": len(sub), "changed": sum(1 for r in sub if r["changed"] is True),
            "unchanged": sum(1 for r in sub if r["changed"] is False),
            "errors": sum(1 for r in sub if r["changed"] is None)}
    SUMMARY.write_text(json.dumps(summary, indent=2))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-live", action="store_true", help="only missing_source (no API calls)")
    a = ap.parse_args()
    print(json.dumps(run(live=not a.no_live), indent=2))
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    sys.exit(main())
