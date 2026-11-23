"""Incremental, restartable ingestion jobs for live scientific sources.

Jobs (each one is independent and safe to re-run; cron / Slurm / systemd timer):
    usgs-continuous  latest instantaneous values (discharge, gage height, ...) per region
    usgs-daily       latest daily summaries (separate cadence: USGS publishes once a day)
    usgs-stations    station metadata per region (slow-changing; weekly)
    firms            NASA FIRMS active fires per region / product, with retry + dedupe

Every job appends only *new* records (deduplicated on the source's own IDs),
writes to ``data/live/`` and records in ``data/live/ingestion_status.json``:
    last_attempt, last_success      -- when *we* last ran / succeeded
    last_observation                -- newest timestamp *in the data* (staleness)
    records_new, records_total, status, error, consecutive_failures
so the dashboard never calls stale data "live".

    python src/ingest_jobs.py usgs-continuous --region "New Jersey"
    python src/ingest_jobs.py firms --region California --days 2
    python src/ingest_jobs.py status
"""
import argparse
import csv
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import firms
import usgs_water as uw

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "data" / "live"
STATUS_PATH = LIVE / "ingestion_status.json"
log = logging.getLogger("ingest")

# (min_lon, min_lat, max_lon, max_lat). USGS covers the US and territories only;
# keep USGS regions state-sized so one request does not page through the nation.
REGIONS = {
    "New Jersey": (-75.6, 38.9, -73.9, 41.4),
    "New York City area": (-74.5, 40.3, -73.6, 41.1),
    "Southern California": (-120.7, 32.5, -114.1, 35.8),
    "California": (-125.0, 32.0, -114.0, 42.0),
    "Houston / Gulf Coast TX": (-96.6, 28.8, -94.3, 30.6),
    "Florida": (-87.7, 24.4, -79.9, 31.1),
    "Pacific Northwest": (-124.8, 42.0, -116.4, 49.0),
    "Colorado": (-109.1, 36.9, -102.0, 41.0),
}
USGS_PARAMS = ("00060", "00065", "00045")

OBS_FIELDS = ["observation_id", "collection", "time_kind", "time_series_id", "monitoring_location_id",
              "parameter_code", "parameter_name", "statistic_id", "time", "date", "value", "unit_of_measure",
              "approval_status", "qualifier", "last_modified", "source_api", "retrieved_at", "region"]
FIRMS_FIELDS = ["detection_key", "product", "latitude", "longitude", "acq_date", "acq_time", "satellite", "instrument",
                "confidence", "frp", "daynight", "bright_ti4", "brightness", "region", "retrieved_at"]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_status(path=STATUS_PATH):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def write_status(job, update, path=STATUS_PATH):
    status = read_status(path)
    prev = status.get(job, {})
    entry = {**prev, **update, "last_attempt": _now()}
    if update.get("status") == "ok":
        entry["last_success"] = entry["last_attempt"]
        entry["consecutive_failures"] = 0
        entry["error"] = None
    else:
        entry["consecutive_failures"] = prev.get("consecutive_failures", 0) + 1
    status[job] = entry
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2))
    tmp.replace(path)          # atomic: a killed job never leaves a half-written status file
    return entry


def append_new(path, rows, key, fields):
    """Append rows whose ``key`` is not already in the CSV. Returns (new, total)."""
    path = Path(path)
    seen = set()
    if path.exists():
        with open(path, newline="", encoding="utf-8") as fh:
            seen = {r[key] for r in csv.DictReader(fh)}
    fresh, batch = [], set()
    for r in rows:
        k = str(r.get(key))
        if k and k not in seen and k not in batch:
            batch.add(k)
            fresh.append(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new_file:
            w.writeheader()
        w.writerows(fresh)
    return len(fresh), len(seen) + len(fresh)


def _job_name(kind, region):
    return f"{kind}:{region}"


def usgs_observations(region, daily=False, client=None, live_dir=LIVE, status_path=STATUS_PATH):
    client = client or uw.USGSClient(use_cache=False)
    job = _job_name("usgs-daily" if daily else "usgs-continuous", region)
    bbox = REGIONS[region]
    try:
        fetch = client.latest_daily if daily else client.latest_continuous
        obs, meta = fetch(bbox=bbox, parameter_codes=USGS_PARAMS)
    except uw.SourceError as exc:
        log.error(json.dumps({"job": job, "error": str(exc)[:300]}))
        return write_status(job, {"status": exc.kind, "error": str(exc)[:300], "source": "USGS"}, status_path)
    for o in obs:
        o["region"] = region
    path = Path(live_dir) / ("usgs_daily.csv" if daily else "usgs_continuous.csv")
    new, total = append_new(path, obs, "observation_id", OBS_FIELDS)
    times = [o.get("time") or o.get("date") for o in obs if o.get("time") or o.get("date")]
    entry = write_status(job, {"status": "ok", "records_new": new, "records_total": total,
                               "records_fetched": len(obs), "stations": len({o["monitoring_location_id"] for o in obs}),
                               "last_observation": max(times) if times else None, "truncated": meta.get("truncated"),
                               "source": "USGS Water Data OGC API v1", "output": str(path)}, status_path)
    log.info(json.dumps({"job": job, **{k: entry[k] for k in ("records_new", "records_total", "last_observation")}}))
    return entry


def usgs_stations(region, client=None, live_dir=LIVE, status_path=STATUS_PATH):
    client = client or uw.USGSClient()
    job = _job_name("usgs-stations", region)
    try:
        st, meta = client.stations(bbox=REGIONS[region], max_items=5000)
    except uw.SourceError as exc:
        return write_status(job, {"status": exc.kind, "error": str(exc)[:300], "source": "USGS"}, status_path)
    path = Path(live_dir) / "usgs_stations.json"
    store = json.loads(path.read_text()) if path.exists() else {}
    for s in st:
        store[s["monitoring_location_id"]] = {**s, "region": region}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store))
    return write_status(job, {"status": "ok", "records_fetched": len(st), "records_total": len(store),
                              "truncated": meta.get("truncated"), "source": "USGS Water Data OGC API v1",
                              "output": str(path)}, status_path)


def firms_key(d, product):
    return "|".join(str(d.get(k, "")) for k in ("latitude", "longitude", "acq_date", "acq_time", "satellite")) + "|" + product


def firms_region(region, days=1, products=("VIIRS_NOAA20_NRT", "VIIRS_SNPP_NRT", "MODIS_NRT"), date=None,
                 fetch=None, retries=3, backoff=5.0, sleep=time.sleep, live_dir=LIVE, status_path=STATUS_PATH):
    """Regional FIRMS ingestion with retry/backoff and deduplication."""
    fetch = fetch or firms.fetch_area_status
    date = date or datetime.now(timezone.utc).date().isoformat()
    bbox = ",".join(str(v) for v in REGIONS[region])
    job = _job_name("firms", region)
    rows, errors, retrieved = [], [], _now()
    for prod in products:
        for attempt in range(retries + 1):
            dets, status, msg = fetch(bbox, date, source=prod, day_range=days)
            if status == "ok":
                break
            if status == "no_key":
                return write_status(job, {"status": "no_key", "error": "FIRMS_MAP_KEY not set", "source": "NASA FIRMS"},
                                    status_path)
            # FIRMS signals rate limits / transient failures as api_error or a text body.
            if attempt < retries:
                sleep(backoff * (2 ** attempt))
        if status != "ok":
            errors.append(f"{prod}: {status} {msg}"[:200])
            continue
        for d in dets:
            rows.append({**d, "product": prod, "region": region, "retrieved_at": retrieved,
                         "detection_key": firms_key(d, prod)})
    if errors and not rows:
        return write_status(job, {"status": "api_error", "error": "; ".join(errors), "source": "NASA FIRMS"},
                            status_path)
    path = Path(live_dir) / "firms_detections.csv"
    new, total = append_new(path, rows, "detection_key", FIRMS_FIELDS)
    last = max((f"{r['acq_date']}T{str(r['acq_time']).zfill(4)[:2]}:{str(r['acq_time']).zfill(4)[2:]}:00+00:00"
                for r in rows if r.get("acq_date")), default=None)
    return write_status(job, {"status": "ok" if not errors else "partial", "records_new": new,
                              "records_total": total, "records_fetched": len(rows), "last_observation": last,
                              "window_days": days, "products": list(products), "error": "; ".join(errors) or None,
                              "source": "NASA FIRMS", "output": str(path)}, status_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Live-source ingestion jobs")
    ap.add_argument("job", choices=["usgs-continuous", "usgs-daily", "usgs-stations", "firms", "status"])
    ap.add_argument("--region", action="append", help="repeatable; default New Jersey")
    ap.add_argument("--days", type=int, default=1, help="FIRMS window (1-10 days)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    if a.job == "status":
        print(json.dumps(read_status(), indent=2))
        return 0
    worst = 0
    for region in a.region or ["New Jersey"]:
        if region not in REGIONS:
            log.error(f"unknown region {region!r}; choose from {list(REGIONS)}")
            return 2
        if a.job == "usgs-continuous":
            e = usgs_observations(region)
        elif a.job == "usgs-daily":
            e = usgs_observations(region, daily=True)
        elif a.job == "usgs-stations":
            e = usgs_stations(region)
        else:
            e = firms_region(region, days=max(1, min(10, a.days)))
        print(json.dumps({"job": a.job, "region": region, **{k: e.get(k) for k in (
            "status", "records_new", "records_total", "last_observation", "error")}}))
        worst = max(worst, 0 if e.get("status") in ("ok", "partial") else 1)
    return worst


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    sys.exit(main())
