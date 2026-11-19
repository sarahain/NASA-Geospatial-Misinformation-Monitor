"""PostGIS persistence tests. Run against a disposable database:

    docker run -d --name misinfo-postgis -e POSTGRES_PASSWORD=devpass -e POSTGRES_DB=misinfo_monitor \\
        -p 55432:5432 postgis/postgis:16-3.4
    TEST_DATABASE_URL=postgresql://postgres:devpass@localhost:55432/misinfo_monitor pytest tests/test_db_store.py

Skipped when TEST_DATABASE_URL is unset or psycopg is not installed.
"""
import json
import os

import pytest

psycopg = pytest.importorskip("psycopg")
DSN = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not DSN, reason="TEST_DATABASE_URL not set")

import db_store  # noqa: E402


@pytest.fixture
def conn():
    c = psycopg.connect(DSN)
    with c.cursor() as cur:
        cur.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    c.commit()
    yield c
    c.close()


def _count(conn, table):
    with conn.cursor() as cur:
        cur.execute(f"SELECT count(*) FROM {table}")
        return cur.fetchone()[0]


def test_migrate_is_idempotent(conn):
    assert db_store.migrate(conn) == [v for v, _ in db_store.MIGRATIONS]
    assert db_store.migrate(conn) == []


def test_live_load_dedupes_and_spatial_query(conn, tmp_path):
    db_store.migrate(conn)
    (tmp_path / "usgs_stations.json").write_text(json.dumps({"USGS-01403060": {
        "monitoring_location_id": "USGS-01403060", "monitoring_location_name": "Raritan River at Bound Brook NJ",
        "latitude": 40.55, "longitude": -74.55, "retrieved_at": "2026-11-19T12:00:00+00:00"}}))
    (tmp_path / "usgs_continuous.csv").write_text(
        "observation_id,collection,time_kind,time_series_id,monitoring_location_id,parameter_code,statistic_id,time,"
        "date,value,unit_of_measure,approval_status,qualifier,last_modified,source_api,retrieved_at,region\n"
        "o1,latest-continuous,instant,ts1,USGS-01403060,00060,00011,2026-11-19T12:00:00+00:00,2026-11-19,900,ft^3/s,"
        "Provisional,,2026-11-19T12:05:00+00:00,u,2026-11-19T12:06:00+00:00,New Jersey\n")
    (tmp_path / "usgs_daily.csv").write_text(
        "observation_id,collection,time_kind,time_series_id,monitoring_location_id,parameter_code,statistic_id,time,"
        "date,value,unit_of_measure,approval_status,qualifier,last_modified,source_api,retrieved_at,region\n"
        "d1,latest-daily,daily,ts2,USGS-01403060,00060,00003,,2026-11-18,850,ft^3/s,Provisional,,,u,,New Jersey\n")
    for _ in range(2):
        out = db_store.load_live(conn, tmp_path)
    assert out["stations"] == 1 and out["observations"] == 2
    assert _count(conn, "usgs_observations") == 2 and _count(conn, "usgs_stations") == 1
    with conn.cursor() as cur:
        cur.execute("SELECT obs_time, obs_date FROM usgs_observations WHERE observation_id = 'd1'")
        t, d = cur.fetchone()
        assert t is None and str(d) == "2026-11-18"
        cur.execute("""SELECT monitoring_location_id FROM usgs_stations
                       WHERE ST_DWithin(geom, ST_MakePoint(-74.53, 40.56)::geography, 5000)""")
        assert cur.fetchone()[0] == "USGS-01403060"


def test_verification_insert_preserves_history(conn):
    db_store.migrate(conn)
    rec = {"claim_id": "c1", "platform": "X", "published_at": "2026-11-16T12:00:00Z", "category": "flood",
           "claim_relevance": "verifiable_claim", "event_date": "2026-11-16", "latitude": 40.56, "longitude": -74.53,
           "verdict": "Supported", "scientific_sources": "USGS Water Data OGC API v1", "observation_ids": ["o1", "o2"],
           "limitations": ["x"], "evidence": {"station_id": "USGS-01403060"}, "model_version": "v1",
           "processed_at": "2026-11-19T12:00:00+00:00"}
    assert db_store.insert_verification(conn, rec)
    assert not db_store.insert_verification(conn, rec)                       # same run -> no duplicate
    assert db_store.insert_verification(conn, dict(rec, verdict="Inconclusive", model_version="v2"))
    assert _count(conn, "verification_results") == 2 and _count(conn, "evidence_observations") == 4
    with conn.cursor() as cur:
        cur.execute("INSERT INTO manual_reviews (claim_id, reviewer_verdict) VALUES ('c1', 'Inconclusive')")
        with pytest.raises(psycopg.errors.CheckViolation):
            cur.execute("""INSERT INTO verification_results (claim_id, verdict, model_version, processed_at)
                           VALUES ('c1', 'False', 'v3', now())""")
