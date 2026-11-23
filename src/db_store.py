"""Optional PostgreSQL/PostGIS persistence for the monitoring pipeline.

The project still runs entirely on files; this module mirrors those files into
PostGIS for spatial queries and multi-user deployments (Kean HPC / Linux VM).

    export DATABASE_URL=postgresql://user:pass@host:5432/misinfo_monitor
    python src/db_store.py migrate          # apply database/schema.sql + migrations/*.sql once
    python src/db_store.py load-live        # data/live USGS + FIRMS -> tables (idempotent upserts)
    python src/db_store.py load-verification [path.jsonl]

Upserts use the sources' own IDs, so re-loading the same file never duplicates rows.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "database"
LIVE = ROOT / "data" / "live"
MIGRATIONS = [("001_baseline", DB_DIR / "schema.sql")] + [
    (p.stem, p) for p in sorted((DB_DIR / "migrations").glob("*.sql"))]


def connect(dsn=None):
    import psycopg
    dsn = dsn or os.environ.get("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL is not set")
    return psycopg.connect(dsn)


def migrate(conn):
    applied = []
    with conn.cursor() as cur:
        cur.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, "
                    "applied_at TIMESTAMPTZ NOT NULL DEFAULT now())")
        cur.execute("SELECT version FROM schema_migrations")
        done = {r[0] for r in cur.fetchall()}
        for version, path in MIGRATIONS:
            if version in done:
                continue
            cur.execute(path.read_text())
            cur.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
            applied.append(version)
    conn.commit()
    return applied


def _f(v):
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def _n(v):
    return None if v in (None, "") else v


GEOM = "CASE WHEN %(lon)s::float8 IS NULL THEN NULL ELSE ST_SetSRID(ST_MakePoint(%(lon)s::float8, %(lat)s::float8), 4326)::geography END"


def upsert_stations(conn, stations):
    sql = f"""INSERT INTO usgs_stations (monitoring_location_id, agency_code, name, site_type_code, state_name,
        county_name, hydrologic_unit_code, drainage_area_sq_mi, latitude, longitude, geom, source_url, retrieved_at)
        VALUES (%(id)s, %(agency)s, %(name)s, %(stype)s, %(state)s, %(county)s, %(huc)s, %(da)s, %(lat)s, %(lon)s,
                {GEOM}, %(url)s, %(ret)s)
        ON CONFLICT (monitoring_location_id) DO UPDATE SET name = EXCLUDED.name, latitude = EXCLUDED.latitude,
            longitude = EXCLUDED.longitude, geom = EXCLUDED.geom, retrieved_at = EXCLUDED.retrieved_at"""
    rows = [{"id": s["monitoring_location_id"], "agency": s.get("agency_code"), "name": s.get("monitoring_location_name"),
             "stype": s.get("site_type_code"), "state": s.get("state_name"), "county": s.get("county_name"),
             "huc": s.get("hydrologic_unit_code"), "da": _f(s.get("drainage_area_sq_mi")), "lat": _f(s.get("latitude")),
             "lon": _f(s.get("longitude")), "url": s.get("source_url"), "ret": _n(s.get("retrieved_at"))}
            for s in stations]
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()
    return len(rows)


def upsert_observations(conn, observations):
    sql = """INSERT INTO usgs_observations (observation_id, collection, time_kind, time_series_id,
        monitoring_location_id, parameter_code, statistic_id, obs_time, obs_date, value, unit_of_measure,
        approval_status, qualifier, last_modified, retrieved_at)
        VALUES (%(observation_id)s, %(collection)s, %(time_kind)s, %(time_series_id)s, %(monitoring_location_id)s,
                %(parameter_code)s, %(statistic_id)s, %(time)s, %(date)s, %(value)s, %(unit_of_measure)s,
                %(approval_status)s, %(qualifier)s, %(last_modified)s, %(retrieved_at)s)
        ON CONFLICT (observation_id) DO UPDATE SET value = EXCLUDED.value,
            approval_status = EXCLUDED.approval_status, last_modified = EXCLUDED.last_modified
        WHERE usgs_observations.last_modified IS DISTINCT FROM EXCLUDED.last_modified"""
    keys = ["observation_id", "collection", "time_kind", "time_series_id", "monitoring_location_id",
            "parameter_code", "statistic_id", "time", "date", "unit_of_measure", "approval_status", "qualifier",
            "last_modified", "retrieved_at"]
    rows = [{**{k: _n(o.get(k)) for k in keys}, "value": _f(o.get("value"))} for o in observations]
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()
    return len(rows)


def upsert_firms(conn, detections):
    sql = f"""INSERT INTO nasa_observations (detection_key, product, satellite, instrument, acq_date, acq_time,
        latitude, longitude, frp, confidence, daynight, geom, retrieved_at, raw_payload)
        VALUES (%(key)s, %(product)s, %(sat)s, %(inst)s, %(date)s, %(time)s, %(lat)s, %(lon)s, %(frp)s, %(conf)s,
                %(dn)s, {GEOM}, %(ret)s, %(raw)s)
        ON CONFLICT (detection_key) DO NOTHING"""
    rows = [{"key": d["detection_key"], "product": d.get("product"), "sat": d.get("satellite"),
             "inst": d.get("instrument"), "date": _n(d.get("acq_date")), "time": d.get("acq_time"),
             "lat": _f(d.get("latitude")), "lon": _f(d.get("longitude")), "frp": _f(d.get("frp")),
             "conf": d.get("confidence"), "dn": d.get("daynight"), "ret": _n(d.get("retrieved_at")),
             "raw": json.dumps(d)} for d in detections]
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
    conn.commit()
    return len(rows)


def insert_verification(conn, rec):
    """Insert one claim_pipeline record (+ claim row and evidence links). A new
    model_version / processed_at adds a row; older results are preserved."""
    with conn.cursor() as cur:
        cur.execute("INSERT INTO claim_categories (category) VALUES (%s) ON CONFLICT DO NOTHING",
                    (rec.get("category") or "unknown",))
        cur.execute("INSERT INTO posts (post_id, platform, created_at) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                    (rec["claim_id"], rec.get("platform") or "X", _n(rec.get("published_at"))))
        cur.execute(f"""INSERT INTO post_claims (claim_id, post_id, category, claim_relevance, llm_category, event_date,
            date_method, date_uncertainty_days, location_text, latitude, longitude, location_confidence, geom,
            classifier_version) VALUES (%(id)s, %(id)s, %(cat)s, %(rel)s, %(llm)s, %(ev)s, %(dm)s, %(du)s, %(loc)s,
            %(lat)s, %(lon)s, %(conf)s, {GEOM}, %(ver)s)
            ON CONFLICT (claim_id) DO UPDATE SET category = EXCLUDED.category, latitude = EXCLUDED.latitude,
              longitude = EXCLUDED.longitude, geom = EXCLUDED.geom""",
                    {"id": rec["claim_id"], "cat": rec.get("category") or "unknown", "rel": rec.get("claim_relevance"),
                     "llm": rec.get("llm_category"), "ev": _n(rec.get("event_date")), "dm": rec.get("date_method"),
                     "du": rec.get("date_uncertainty_days"), "loc": rec.get("location_text"),
                     "lat": _f(rec.get("latitude")), "lon": _f(rec.get("longitude")),
                     "conf": _f(rec.get("location_confidence")), "ver": rec.get("model_version")})
        cur.execute("""INSERT INTO verification_results (claim_id, verdict, category, scientific_sources, distance_km,
            temporal_difference_hours, uncertainty, explanation, limitations, evidence, model_version, processed_at)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (claim_id, model_version, processed_at) DO NOTHING RETURNING result_id""",
                    (rec["claim_id"], rec["verdict"], rec.get("category"), rec.get("scientific_sources"),
                     _f(rec.get("distance_km")), _f(rec.get("temporal_difference_hours")), rec.get("uncertainty"),
                     rec.get("explanation"), json.dumps(rec.get("limitations") or []),
                     json.dumps(rec.get("evidence") or {}, default=str), rec["model_version"], rec["processed_at"]))
        row = cur.fetchone()
        if row:
            src = "usgs" if "USGS" in str(rec.get("scientific_sources")) else "nasa_firms"
            for oid in rec.get("observation_ids") or []:
                if oid:
                    cur.execute("INSERT INTO evidence_observations VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                                (row[0], src, oid))
    conn.commit()
    return bool(row)


def record_job(conn, job, entry):
    with conn.cursor() as cur:
        cur.execute("""INSERT INTO ingestion_jobs (job, status, records_new, records_total, last_observation, error)
                       VALUES (%s,%s,%s,%s,%s,%s)""",
                    (job, entry.get("status"), entry.get("records_new"), entry.get("records_total"),
                     entry.get("last_observation"), entry.get("error")))
    conn.commit()


def _csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_live(conn, live_dir=LIVE):
    live_dir = Path(live_dir)
    out = {}
    st = live_dir / "usgs_stations.json"
    out["stations"] = upsert_stations(conn, list(json.loads(st.read_text()).values())) if st.exists() else 0
    known = None
    with conn.cursor() as cur:
        cur.execute("SELECT monitoring_location_id FROM usgs_stations")
        known = {r[0] for r in cur.fetchall()}
    obs = _csv(live_dir / "usgs_continuous.csv") + _csv(live_dir / "usgs_daily.csv")
    out["observations"] = upsert_observations(conn, obs)
    out["observations_without_station_metadata"] = sum(o["monitoring_location_id"] not in known for o in obs)
    out["firms"] = upsert_firms(conn, _csv(live_dir / "firms_detections.csv"))
    status = live_dir / "ingestion_status.json"
    if status.exists():
        for job, e in json.loads(status.read_text()).items():
            record_job(conn, job, e)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["migrate", "load-live", "load-verification"])
    ap.add_argument("path", nargs="?")
    a = ap.parse_args(argv)
    conn = connect()
    if a.cmd == "migrate":
        print(json.dumps({"applied": migrate(conn)}))
    elif a.cmd == "load-live":
        print(json.dumps(load_live(conn, a.path or LIVE)))
    else:
        path = Path(a.path or ROOT / "data" / "processed" / "claim_verification.jsonl")
        n = sum(insert_verification(conn, json.loads(line)) for line in path.read_text().splitlines() if line.strip())
        print(json.dumps({"inserted": n}))
    return 0


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    sys.exit(main())
