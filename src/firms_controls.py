"""Wildfire verification experiments against the NASA FIRMS archive (Weeks 9-10).

For real wildfire claims with a resolved place and date, the same matcher is
run on:

    true          the claimed place and date
    wrong_place   the claimed date, 2 degrees of latitude away (~220 km)
    wrong_time    the claimed place, 30 days earlier
    wrong_year    the claimed place, 365 days earlier (same season, unrelated period)

and, as an unrelated-event control, on real *flood* claims (their place and
date, fire detections). Each condition is scored at 5, 10, 25 and 50 km with
the pipeline's 48 h window. If the match rate for the true claims is not
clearly above the controls, a "supported" match carries little information.

A coverage control asks FIRMS for a date before the VIIRS and MODIS archives
begin. The expected result is ``no_coverage`` and the outcome SOURCE_UNAVAILABLE,
never a contradiction.

Every query is for the claim's own historical date, served by the product
whose published date range contains it (``firms.data_availability``). Raw
responses are cached under ``data/cache/firms_controls/`` so an interrupted
run resumes without repeating requests; failed requests are recorded as
failed, never as "no fire".

    python src/firms_controls.py --max-keys 300        # network, needs FIRMS_MAP_KEY
    python src/firms_controls.py --offline             # recompute from cache only
"""
import argparse
import hashlib
import json
import logging
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence_fusion as ef  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import firms  # noqa: E402
import paths  # noqa: E402
import satellite_verification as sv  # noqa: E402
import scientific_eval as se  # noqa: E402
import verification_outcomes as vo  # noqa: E402
import verify  # noqa: E402

log = logging.getLogger("firms_controls")
CACHE_DIR = paths.CACHE / "firms_controls"
RESULTS_JSON = paths.EVALUATION / "week9_firms_controls.json"
THRESHOLDS_CSV = paths.EVALUATION / "week9_threshold_sensitivity.csv"
DETAIL_CSV = paths.EVALUATION / "week9_firms_controls_detail.csv"
HALF_WIDTH_DEG = 0.75          # covers a 50 km radius up to ~48 degrees latitude
WINDOW_HOURS = sv.TIME_HOURS
SHIFT_LAT_DEG = 2.0
CONDITIONS = ("true", "wrong_place", "wrong_time", "wrong_year")
MIN_INTERVAL_S = 0.4


def bbox(lat, lon, half=HALF_WIDTH_DEG):
    return f"{lon - half:.4f},{max(-90.0, lat - half):.4f},{lon + half:.4f},{min(90.0, lat + half):.4f}"


def _cache_path(source, box, start, day_range):
    key = hashlib.sha1(f"{source}|{box}|{start}|{day_range}".encode()).hexdigest()
    return CACHE_DIR / f"{key}.json"


class Fetcher:
    """Cached FIRMS area requests with a minimum interval and bounded retries."""

    def __init__(self, offline=False, sleep=time.sleep, fetch=None, retries=2):
        self.offline, self.sleep, self.retries = offline, sleep, retries
        self.fetch = fetch or firms.fetch_area_status
        self.requests = self.cache_hits = self.failures = 0
        self._last = 0.0

    def get(self, lat, lon, start, source, day_range=sv.DAY_RANGE):
        box = bbox(lat, lon)
        path = _cache_path(source, box, start, day_range)
        if path.exists():
            try:
                entry = json.loads(path.read_text())
                self.cache_hits += 1
                return entry["detections"], "ok", "cached"
            except (ValueError, KeyError):
                pass
        if self.offline:
            return None, "not_retrieved", "offline and not cached"
        status, msg, dets = "api_error", "", None
        for attempt in range(self.retries + 1):
            wait = MIN_INTERVAL_S - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            self.requests += 1
            dets, status, msg = self.fetch(box, start, source=source, day_range=day_range)
            if status == "ok" or status == "no_key":
                break
            self.sleep(2.0 * (attempt + 1))
        if status != "ok":
            self.failures += 1
            return None, status, msg
        keep = [{k: d.get(k) for k in ("latitude", "longitude", "acq_date", "acq_time", "confidence", "frp",
                                       "satellite")} for d in dets]
        paths.atomic_write_json(path, {"source": source, "bbox": box, "start": start, "day_range": day_range,
                                       "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                       "detections": keep}, indent=None)
        return keep, "ok", ""


def nearest_within_window(lat, lon, claim_dt, detections, hours=WINDOW_HOURS):
    """Distance (km) to the nearest detection inside the time window, or None."""
    best = None
    for d in detections or []:
        try:
            dist = verify.haversine(lat, lon, float(d["latitude"]), float(d["longitude"]))
        except (TypeError, ValueError, KeyError):
            continue
        dt = sv.detection_time(d)
        if dt is None or abs((dt - claim_dt).total_seconds()) / 3600.0 > hours:
            continue
        if best is None or dist < best:
            best = dist
    return best


def query(lat, lon, claim_dt, fetcher, availability):
    """Nearest in-window detection across VIIRS and MODIS for one place/time.
    Returns {status, nearest_km, sensors:{...}}; status is ok / no_coverage / failed."""
    start = (claim_dt.date() - timedelta(days=sv.WINDOW_DAYS_BEFORE)).isoformat()
    day = claim_dt.date().isoformat()
    sensors, nearest = {}, None
    for sensor in sv.SENSORS:
        source = firms.choose_sensor_source(day, sensor, availability=availability)
        if not sv._in_range(day, availability, source):
            sensors[sensor] = {"source": source, "status": "no_coverage"}
            continue
        dets, status, _ = fetcher.get(lat, lon, start, source)
        sensors[sensor] = {"source": source, "status": status, "detections": len(dets) if dets is not None else None}
        if status == "ok":
            km = nearest_within_window(lat, lon, claim_dt, dets)
            sensors[sensor]["nearest_km"] = None if km is None else round(km, 2)
            if km is not None and (nearest is None or km < nearest):
                nearest = km
    statuses = {s["status"] for s in sensors.values()}
    status = "ok" if "ok" in statuses else "no_coverage" if statuses <= {"no_coverage"} else "failed"
    return {"status": status, "nearest_km": None if nearest is None else round(nearest, 2), "sensors": sensors}


def variants(lat, lon, claim_dt):
    shifted = lat + SHIFT_LAT_DEG if lat + SHIFT_LAT_DEG <= 60 else lat - SHIFT_LAT_DEG
    return {"true": (lat, lon, claim_dt), "wrong_place": (shifted, lon, claim_dt),
            "wrong_time": (lat, lon, claim_dt - timedelta(days=30)),
            "wrong_year": (lat, lon, claim_dt - timedelta(days=365))}


def eligible(claims, category):
    out = []
    for r in claims:
        if r.get("category") != category or r.get("claim_relevance") != "verifiable_claim":
            continue
        if r.get("latitude") in (None, "") or not r.get("published_at"):
            continue
        dt = sv.parse_claim_time(r.get("published_at"))
        if dt is None:
            continue
        out.append({"claim_id": str(r["claim_id"]), "latitude": float(r["latitude"]),
                    "longitude": float(r["longitude"]), "claim_dt": dt, "category": category,
                    "ambiguity_status": r.get("ambiguity_status")})
    return out


def place_key(c):
    return (round(c["latitude"], 2), round(c["longitude"], 2), c["claim_dt"].date().isoformat())


def sample_keys(claims, max_keys, seed=0):
    """One representative claim per distinct place/day, sampled reproducibly."""
    by_key = defaultdict(list)
    for c in claims:
        by_key[place_key(c)].append(c)
    keys = sorted(by_key)
    random.Random(seed).shuffle(keys)
    keys = keys[:max_keys] if max_keys else keys
    return {k: by_key[k] for k in keys}


def rate_table(rows, radii=vo.RADII_KM):
    """{condition: {radius: {matched, n, rate, ci95}}} over rows with status ok."""
    out = {}
    for cond in sorted({r["condition"] for r in rows}):
        ok = [r for r in rows if r["condition"] == cond and r["status"] == "ok"]
        out[cond] = {"queried": sum(r["condition"] == cond for r in rows), "usable": len(ok), "by_radius_km": {}}
        for radius in radii:
            k = sum(r["nearest_km"] is not None and r["nearest_km"] <= radius for r in ok)
            out[cond]["by_radius_km"][str(radius)] = {
                "matched": k, "n": len(ok), "rate": round(k / len(ok), 3) if ok else None,
                "ci95": se.wilson_interval(k, len(ok))}
    return out


def coverage_control(claims, availability, cfg, limit=50):
    """Ask for a date before either archive begins; nothing may be contradicted."""
    starts = [availability[s][0] for s in ("VIIRS_SNPP_SP", "MODIS_SP") if availability.get(s, ("", ""))[0]]
    if len(starts) < 2:
        return {"status": "skipped: availability table lacks archive start dates"}
    before = datetime.fromisoformat(min(starts)).replace(tzinfo=timezone.utc) - timedelta(days=400)
    fetcher = Fetcher(offline=True)
    outcomes, statuses = Counter(), Counter()
    for c in claims[:limit]:
        q = query(c["latitude"], c["longitude"], before, fetcher, availability)
        statuses[q["status"]] += 1
        rec = {"claim_id": c["claim_id"], "category": "wildfire", "claim_relevance": "verifiable_claim",
               "latitude": c["latitude"], "longitude": c["longitude"], "event_date": before.date().isoformat(),
               "ambiguity_status": "resolved", "display_name": "a, b, c",
               "evidence": {f"{s.lower()}_status": q["sensors"][s]["status"] for s in sv.SENSORS}}
        outcomes[vo.assess(rec, [], cfg)["outcome"]] += 1
    return {"query_date": before.date().isoformat(), "archive_starts": sorted(starts), "claims": min(limit, len(claims)),
            "firms_status": dict(statuses), "outcomes": dict(outcomes),
            "contradicted": outcomes.get("CONTRADICTED", 0), "requests_sent": fetcher.requests}


def run(max_keys=300, flood_keys=150, offline=False, seed=0, claims=None, availability=None, fetcher=None):
    cfg = ef.load_config()
    claims = claims if claims is not None else ef.load_claims()
    availability = availability if availability is not None else (None if offline else firms.data_availability())
    if availability is None:
        cached = CACHE_DIR / "availability.json"
        availability = {k: tuple(v) for k, v in json.loads(cached.read_text()).items()} if cached.exists() else None
    elif not offline:
        paths.atomic_write_json(CACHE_DIR / "availability.json", availability)
    if not availability:
        return {"status": "blocked: FIRMS availability table could not be retrieved (key or network)"}
    fetcher = fetcher or Fetcher(offline=offline)

    fire = sample_keys(eligible(claims, "wildfire"), max_keys, seed)
    flood = sample_keys(eligible(claims, "flood"), flood_keys, seed)
    rows, t0 = [], time.perf_counter()
    for i, (key, group) in enumerate(fire.items(), 1):
        c = group[0]
        for cond, (lat, lon, dt) in variants(c["latitude"], c["longitude"], c["claim_dt"]).items():
            q = query(lat, lon, dt, fetcher, availability)
            rows.append({"claim_id": c["claim_id"], "claims_at_place_day": len(group), "category": "wildfire",
                         "condition": cond, "latitude": round(lat, 3), "longitude": round(lon, 3),
                         "query_date": dt.date().isoformat(), "status": q["status"], "nearest_km": q["nearest_km"],
                         "viirs_source": q["sensors"]["VIIRS"]["source"], "modis_source": q["sensors"]["MODIS"]["source"]})
        if i % 25 == 0:
            log.info(json.dumps({"event": "progress", "fire_keys": i, "of": len(fire), "requests": fetcher.requests,
                                 "cache_hits": fetcher.cache_hits, "failures": fetcher.failures,
                                 "elapsed_s": round(time.perf_counter() - t0, 1)}))
    for key, group in flood.items():
        c = group[0]
        q = query(c["latitude"], c["longitude"], c["claim_dt"], fetcher, availability)
        rows.append({"claim_id": c["claim_id"], "claims_at_place_day": len(group), "category": "flood",
                     "condition": "unrelated_event_flood", "latitude": round(c["latitude"], 3),
                     "longitude": round(c["longitude"], 3), "query_date": c["claim_dt"].date().isoformat(),
                     "status": q["status"], "nearest_km": q["nearest_km"],
                     "viirs_source": q["sensors"]["VIIRS"]["source"], "modis_source": q["sensors"]["MODIS"]["source"]})

    table = rate_table(rows)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "NASA FIRMS area API (VIIRS + MODIS, NRT or SP archive chosen by published date range)",
        "design": {"window_hours": WINDOW_HOURS, "radii_km": list(vo.RADII_KM), "bbox_half_width_deg": HALF_WIDTH_DEG,
                   "wrong_place_shift_deg_lat": SHIFT_LAT_DEG, "wrong_time_days": 30, "wrong_year_days": 365,
                   "unit": "one representative claim per distinct place (0.01 deg) and day", "seed": seed},
        "wildfire_claims_eligible": len(eligible(claims, "wildfire")),
        "wildfire_place_days_sampled": len(fire), "flood_place_days_sampled": len(flood),
        "requests_sent": fetcher.requests, "cache_hits": fetcher.cache_hits, "failed_requests": fetcher.failures,
        "status_counts": {c: dict(Counter(r["status"] for r in rows if r["condition"] == c))
                          for c in sorted({r["condition"] for r in rows})},
        "match_rates": table,
        "coverage_control": coverage_control([g[0] for g in fire.values()], availability, cfg),
        "limitations": [
            "Posting time stands in for event time, as in the pipeline.",
            "FIRMS also records persistent heat sources (industry, flares, agriculture); the wrong-time and "
            "wrong-year rates estimate how often such a source alone would produce a match.",
            "Claims are automated extractions; no claim here has a human-verified truth label.",
        ],
    }
    paths.atomic_write_json(RESULTS_JSON, report)
    lines = ["condition,radius_km,matched,n,rate,ci95_low,ci95_high"]
    for cond, t in table.items():
        for radius, v in t["by_radius_km"].items():
            ci = v["ci95"] or ["", ""]
            lines.append(f"{cond},{radius},{v['matched']},{v['n']},{'' if v['rate'] is None else v['rate']},{ci[0]},{ci[1]}")
    paths.atomic_write_text(THRESHOLDS_CSV, "\n".join(lines) + "\n")
    cols = list(rows[0]) if rows else []
    paths.atomic_write_text(DETAIL_CSV, "\n".join(
        [",".join(cols)] + [",".join("" if r[c] is None else str(r[c]) for c in cols) for r in rows]) + "\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-keys", type=int, default=300, help="distinct wildfire place/days to query")
    ap.add_argument("--flood-keys", type=int, default=150)
    ap.add_argument("--offline", action="store_true", help="use cached responses only")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    with tracking.track("firms_controls", config={"max_keys": a.max_keys, "flood_keys": a.flood_keys,
                                                  "offline": a.offline, "half_width": HALF_WIDTH_DEG},
                        seed=a.seed, datasets=[paths.PROCESSED / "claim_verification.jsonl"]) as rec:
        report = run(a.max_keys, a.flood_keys, a.offline, a.seed)
        rec["results"] = {k: report.get(k) for k in ("match_rates", "coverage_control", "requests_sent",
                                                     "failed_requests", "status")}
        rec["limitations"] = report.get("limitations", [])
    print(json.dumps({k: v for k, v in report.items() if k != "design"}, indent=2))
    return 0 if "match_rates" in report else 1


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(paths.ROOT / ".env")
    sys.exit(main())
