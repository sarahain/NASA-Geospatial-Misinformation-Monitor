"""Weeks 7-8 research platform tests -- all offline (fixtures / synthetic claims only)."""
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import collection_budget  # noqa: E402
import dedup  # noqa: E402
import device  # noqa: E402
import evidence_adapters as ea  # noqa: E402
import evidence_enrich  # noqa: E402
import evidence_fusion as ef  # noqa: E402
import evidence_graph  # noqa: E402
import experiment_tracking  # noqa: E402
import manifest  # noqa: E402
import parallel_runner  # noqa: E402
import paths  # noqa: E402
import privacy  # noqa: E402
import scientific_eval as se  # noqa: E402
import synthetic_fixtures as fx  # noqa: E402

CFG = ef.load_config()


def claim(**kw):
    base = {"claim_id": "c1", "category": "wildfire", "claim_relevance": "verifiable_claim", "latitude": 34.03,
            "longitude": -118.69, "event_date": "2025-06-10", "published_at": "2025-06-10T20:00:00Z",
            "ambiguity_status": "resolved", "verdict": "Inconclusive",
            "display_name": "Malibu, Los Angeles County, California, 90265, United States"}
    base.update(kw)
    return base


def obs(group="satellite_active_fire", family="viirs", relation="supports", distance=2.0, hours=3.0, quality=1.0,
        **kw):
    return ea.EvidenceRecord(source_name="test", product_id="p", source_reference="ref", independence_group=group,
                             family=family, relation=relation, assertion_addressed="a", observation_id=kw.pop(
                                 "oid", f"{group}-{family}-{distance}"), distance_km=distance,
                             time_offset_hours=hours, quality=quality, **kw)


# ------------------------------------------------------------------- paths
def test_atomic_write_and_truncated_jsonl(tmp_path):
    p = paths.atomic_write_jsonl(tmp_path / "a" / "x.jsonl", [{"i": 1}, {"i": 2}])
    assert not list(p.parent.glob("*.tmp"))
    with open(p, "a") as fh:
        fh.write('{"i": 3, "trunc')            # job killed mid-write
    assert [r["i"] for r in paths.read_jsonl(p)] == [1, 2]


def test_dumps_line_keeps_one_physical_line():
    assert len(paths.dumps_line({"t": "a\u2028b\u2029c\x85d"}).splitlines()) == 1


def test_data_dir_is_configurable(tmp_path):
    out = subprocess.run([sys.executable, "-c", "import paths; print(paths.PROCESSED); print(paths.SCRATCH)"],
                         cwd=ROOT / "src", capture_output=True, text=True,
                         env={**os.environ, "MONITOR_DATA_DIR": str(tmp_path / "d"),
                              "MONITOR_SCRATCH_DIR": str(tmp_path / "s")})
    assert out.stdout.split() == [str(tmp_path / "d" / "processed"), str(tmp_path / "s")]


# ------------------------------------------------------------------ device
def test_device_auto_and_explicit(monkeypatch):
    monkeypatch.delenv("NLP_DEVICE", raising=False)
    assert device.resolve_device() in ("cuda", "mps", "cpu")
    assert device.resolve_device("cpu") == "cpu"
    with pytest.raises(ValueError):
        device.resolve_device("tpu")
    if not device.available_devices()["cuda"]:
        with pytest.raises(RuntimeError):       # explicit GPU request never falls back silently
            device.resolve_device("cuda")


def test_worker_count_follows_slurm_allocation(monkeypatch):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    assert device.worker_count() == 6
    assert device.worker_count(3) == 3


# ---------------------------------------------------------------- adapters
REQUIRED_FIELDS = {"source_name", "product_id", "source_reference", "observation_time", "publication_time",
                   "retrieved_at", "latitude", "longitude", "geometry", "spatial_resolution_m", "units",
                   "quality_flags", "temporal_coverage", "distance_km", "time_offset_hours", "claim_categories",
                   "limitations"}


def test_evidence_record_has_every_required_field():
    assert REQUIRED_FIELDS <= set(ea.EvidenceRecord.__dataclass_fields__)
    r = obs()
    assert ea.record_from_dict(r.to_dict()).to_dict() == r.to_dict()


def test_geodesic_distance_is_ellipsoidal():
    assert ea.geodesic_km(0, 0, 0, 1) == pytest.approx(111.32, abs=0.05)      # 1 degree of longitude at the equator
    assert ea.geodesic_km(0, 0, 1, 0) == pytest.approx(110.57, abs=0.05)      # 1 degree of latitude (flattening)


def test_firms_adapter_converts_stored_detections():
    rec = claim(evidence={"viirs_status": "ok", "viirs_source": "VIIRS_SNPP_NRT", "modis_status": "no_key"},
                processed_at="2025-06-11T00:00:00+00:00")
    store = {"c1": {"VIIRS": [
        {"latitude": "34.05", "longitude": "-118.70", "acq_date": "2025-06-10", "acq_time": "930", "confidence": "h",
         "frp": "12.5", "distance_km": 2.4, "hours_diff": -10.5, "matched": True},
        {"latitude": "34.4", "longitude": "-118.2", "acq_date": "2025-06-10", "acq_time": "2130", "confidence": "l",
         "frp": "0.5", "distance_km": 60.0, "hours_diff": 1.5, "matched": False}]}}
    recs = ea.FirmsAdapter().from_record(rec, det_store=store)
    assert [r.relation for r in recs] == ["supports", "neutral"]
    near, far = recs
    assert near.latitude == 34.05 and near.spatial_resolution_m == 375.0 and near.quality == 1.0
    assert near.available_when_posted is True            # NRT, acquired 09:30, +3 h lag, posted 20:00
    assert far.available_when_posted is False             # public only after the post
    assert far.quality < 0.4                              # low confidence and very low FRP


def test_firms_archive_product_is_retrospective_only():
    rec = claim(evidence={"viirs_status": "ok", "viirs_source": "VIIRS_SNPP_SP"})
    store = {"c1": {"VIIRS": [{"latitude": "34.05", "longitude": "-118.7", "acq_date": "2025-06-09",
                               "acq_time": "930", "confidence": "n", "frp": "5", "distance_km": 2.0,
                               "hours_diff": -34, "matched": True}]}}
    assert ea.FirmsAdapter().from_record(rec, det_store=store)[0].available_when_posted is False


@pytest.mark.parametrize("verdict,relation", [("Supported", "supports"), ("Contradicted", "contradicts"),
                                              ("Inconclusive", "neutral")])
def test_usgs_adapter_relation_follows_gauge_assessment(verdict, relation):
    rec = claim(category="flood", verdict=verdict, measurements=[{"time": "2025-06-09", "value": 10}],
                evidence={"station_id": "USGS-1", "parameter_code": "00060", "series_kind": "daily",
                          "hydrologic_relevance": "named_waterbody_match", "approval_status": "Approved",
                          "distance_km": 1.2, "peak_value": 300.0, "unit": "ft^3/s"})
    r = ea.UsgsWaterAdapter().from_record(rec)[0]
    assert r.relation == relation and r.quality == 1.0 and r.distance_km == 1.2


def _lsr(typ, lat, lon, valid="2025-06-10T18:00:00Z", pid="202506101830-KLOX-NWUS56-LSRLOX"):
    return {"typetext": typ, "lat": lat, "lon": lon, "valid": valid, "product_id": pid, "source": "Trained Spotter",
            "wfo": "LOX", "magf": None, "unit": None, "qualifier": None, "city": "x", "st": "CA"}


def test_storm_reports_direct_context_and_filters(tmp_path, monkeypatch):
    a = ea.StormReportAdapter(cache_dir=tmp_path)
    reports = [_lsr("FLASH FLOOD", 34.05, -118.70), _lsr("HEAVY RAIN", 34.10, -118.60),
               _lsr("FLASH FLOOD", 35.5, -118.7), _lsr("SNOW", 34.05, -118.70)]
    monkeypatch.setattr(a, "day_reports", lambda day, **k: reports if day == date(2025, 6, 10) else [])
    c = claim(category="flood", text="Flash flooding on PCH right now")
    recs = a.fetch(c)
    assert sorted((r.measurement, r.relation) for r in recs) == [("FLASH FLOOD", "supports"), ("HEAVY RAIN", "context")]
    direct = next(r for r in recs if r.relation == "supports")
    assert direct.distance_km < 5 and direct.time_offset_hours == 0
    assert direct.publication_time_known and direct.available_when_posted      # issued 18:30, posted 20:00
    assert a.fetch(dict(c, latitude=41.0, longitude=28.9)) == []               # Istanbul: outside NWS coverage
    assert a.fetch(dict(c, event_date=None)) == []
    wild = a.fetch(claim(category="wildfire", text="fire near Malibu"))
    assert wild == []                                                          # flood reports say nothing about a fire


def test_storm_report_subtypes_follow_the_claim():
    assert ea.lsr_subtypes({"category": "severe_weather", "text": "Tornado on the ground near Moore"}) == ("tornado",)
    assert ea.lsr_subtypes({"category": "flood", "text": "streets underwater"}) == ("flood",)
    assert ea.lsr_subtypes({"category": "severe_weather", "text": "stay safe everyone"}) == ()


class _Resp:
    status_code, headers, text = 200, {}, ""

    def __init__(self, payload):
        self._p = payload

    def json(self):
        return self._p


class _Session:
    def __init__(self, payload):
        self.payload, self.calls = payload, 0

    def get(self, url, **kw):
        self.calls += 1
        return _Resp(self.payload)


def test_nasa_power_thresholds_fill_values_and_cache(tmp_path):
    payload = {"properties": {"parameter": {"PRECTOTCORR": {"20250609": 3.0, "20250610": 48.0, "20250611": -999.0},
                                            "WS10M_MAX": {"20250609": 4.0, "20250610": 6.0, "20250611": 5.0}}}}
    s = _Session(payload)
    a = ea.NasaPowerAdapter(cache_dir=tmp_path)
    recs = a.fetch(claim(category="flood", text="river flooding downtown"), session=s)
    rain = next(r for r in recs if r.measurement == "PRECTOTCORR")
    wind = next(r for r in recs if r.measurement == "WS10M_MAX")
    assert rain.value == 48.0 and rain.relation == "context"       # heavy rain is context for a flood, not proof
    assert rain.observation_time == "2025-06-10" and wind.relation == "neutral"
    assert rain.independence_group == ea.OpenMeteoAdapter.independence_group    # reanalysis, not independent
    a.fetch(claim(category="flood", text="river flooding downtown"), session=s)
    assert s.calls == 1                                             # second call served from the disk cache


def test_blocked_sources_never_return_data(monkeypatch):
    for env in ("AIRNOW_API_KEY", "AQS_KEY", "AQS_EMAIL", "EARTHDATA_TOKEN"):
        monkeypatch.delenv(env, raising=False)
    for cls in ea.BLOCKED_ADAPTERS:
        a = cls()
        assert a.available()[0] is False and a.fetch(claim()) == [] and a.probe()["ok"] is False


def test_source_status_offline_makes_no_request(monkeypatch):
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("network used"))
    rows = ea.source_status(offline=True)
    states = {r["source"]: r["state"] for r in rows}
    assert states["EPA Air Quality System"] == "not implemented"
    assert states["NWS Local Storm Reports (IEM archive)"] == "not probed (offline)"


def test_enrich_is_resumable_and_text_free(tmp_path):
    class Fake(ea.EvidenceAdapter):
        categories = ("flood",)
        calls = 0

        def fetch(self, c, session=None):
            Fake.calls += 1
            return [obs(group="storm_report", family="lsr")]
    claims = [claim(claim_id=str(i), category="flood", original_claim="SECRET POST TEXT") for i in range(3)]
    claims.append(claim(claim_id="x", category="flood", latitude=None))
    out = tmp_path / "live.jsonl"
    first = evidence_enrich.run(output=out, claims=claims, adapters={"lsr": Fake()})
    second = evidence_enrich.run(output=out, claims=claims, adapters={"lsr": Fake()})
    assert first["claims_processed"] == 3 and second["claims_processed"] == 0 and Fake.calls == 3
    assert "SECRET" not in out.read_text()


# ------------------------------------------------------------------ fusion
def test_strong_nearby_observation_supports():
    out = ef.fuse(claim(), [obs()], CFG)
    assert out["verdict"] == "SUPPORTED" and out["independent_groups_supporting"] == ["satellite_active_fire"]
    assert "not a probability" in out["score_type"] and out["evidence"][0]["reference"] == "ref"


def test_missing_evidence_is_never_contradiction():
    out = ef.fuse(claim(), [], CFG)
    assert out["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert any("absence of data" in lim for lim in out["limitations"])
    neutral_only = ef.fuse(claim(), [obs(relation="neutral")], CFG)
    assert neutral_only["verdict"] == "INSUFFICIENT_EVIDENCE" and neutral_only["contradiction_score"] == 0


def test_only_positive_contradicting_evidence_contradicts():
    out = ef.fuse(claim(category="flood"), [obs(group="stream_gauge", family="usgs:00060", relation="contradicts")],
                  CFG)
    assert out["verdict"] == "CONTRADICTED"
    both = ef.fuse(claim(category="flood"), [obs(group="stream_gauge", family="usgs:00060", relation="contradicts",
                                                  quality=0.6),
                                             obs(group="street_flood_sensor", family="fn", distance=0.05)], CFG)
    assert both["verdict"] != "CONTRADICTED"          # stronger direct support outweighs a weaker contradiction


def test_context_alone_cannot_support():
    recs = [obs(group="weather_reanalysis", family="era5", relation="context", distance=None, hours=None),
            obs(group="storm_report", family="lsr", relation="context", distance=1.0, hours=0)]
    out = ef.fuse(claim(category="flood"), recs, CFG)
    assert out["verdict"] == "PARTIALLY_SUPPORTED" and out["heuristic_evidence_score"] == 0


def test_reanalysis_alone_never_reaches_supported():
    best = obs(group="weather_reanalysis", family="era5", distance=0.0, hours=0.0, quality=0.7)
    assert ef.fuse(claim(category="severe_weather"), [best], CFG)["verdict"] == "PARTIALLY_SUPPORTED"


def test_correlated_products_are_not_independent_confirmations():
    viirs = obs(distance=12, hours=20, quality=0.8)
    modis = obs(family="modis", distance=12, hours=20, quality=0.8)
    report = obs(group="storm_report", family="lsr", distance=12, hours=20, quality=0.8)
    same_group = ef.fuse(claim(), [viirs, modis], CFG)["heuristic_evidence_score"]
    two_groups = ef.fuse(claim(), [viirs, report], CFG)["heuristic_evidence_score"]
    one = ef.fuse(claim(), [viirs], CFG)["heuristic_evidence_score"]
    assert one < same_group < two_groups
    repeats = ef.fuse(claim(), [viirs] * 30, CFG)["heuristic_evidence_score"]
    assert repeats == one                              # 30 pixels from one sensor are one observation family


def test_naive_counting_inflates_support():
    weak = [obs(distance=20, hours=40, quality=0.4, oid=str(i)) for i in range(25)]
    assert ef.fuse(claim(), weak, CFG)["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert ef.fuse(claim(), weak, CFG, naive=True)["verdict"] == "SUPPORTED"


def test_wrong_place_and_wrong_time_lose_support():
    assert ef.fuse(claim(), [obs(distance=2, hours=3)], CFG)["verdict"] == "SUPPORTED"
    far = ef.fuse(claim(), [obs(distance=24.9, hours=47.9, quality=0.8)], CFG)
    assert far["verdict"] != "SUPPORTED" and far["heuristic_evidence_score"] < 0.5


@pytest.mark.parametrize("change,reason", [
    ({"ambiguity_status": "ambiguous"}, "ambiguous"),
    ({"display_name": "California, United States"}, "state/country-sized"),
])
def test_vague_or_ambiguous_place_caps_verdict(change, reason):
    out = ef.fuse(claim(**change), [obs(), obs(group="storm_report", family="lsr")], CFG)
    assert out["verdict"] == "PARTIALLY_SUPPORTED" and any(reason in c for c in out["caps_applied"])


def test_forecast_and_retrospective_posts_are_capped():
    forecast = ef.claim_context(claim(), {"c1": {"forecast_or_warning"}}, CFG)
    assert ef.fuse(claim(), [obs()], CFG, forecast)["verdict"] == "PARTIALLY_SUPPORTED"
    retro = ef.claim_context(claim(date_method="publication_date"), {"c1": {"retrospective"}}, CFG)
    assert any("earlier event" in c for c in retro["caps"])
    mixed = ef.claim_context(claim(), {"c1": {"forecast_or_warning", "current_observation"}}, CFG)
    assert mixed["caps"] == []


def test_unverifiable_and_unlocated_claims():
    assert ef.fuse(claim(claim_relevance="opinion"), [obs()], CFG)["verdict"] == "UNVERIFIABLE"
    assert ef.fuse(claim(category="land_change"), [obs()], CFG)["verdict"] == "UNVERIFIABLE"
    assert ef.fuse(claim(latitude=None), [obs()], CFG)["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert ef.fuse(claim(event_date=None), [obs()], CFG)["verdict"] == "INSUFFICIENT_EVIDENCE"


def test_as_posted_verdict_uses_only_public_evidence():
    out = ef.fuse(claim(), [obs(available_when_posted=False)], CFG)
    assert (out["verdict"], out["verdict_as_posted"]) == ("SUPPORTED", "INSUFFICIENT_EVIDENCE")
    out = ef.fuse(claim(), [obs(available_when_posted=True)], CFG)
    assert out["verdict_as_posted"] == "SUPPORTED"


def test_group_filter_supports_ablations():
    recs = [obs(), obs(group="storm_report", family="lsr")]
    assert ef.fuse(claim(), recs, CFG, groups={"stream_gauge"})["verdict"] == "INSUFFICIENT_EVIDENCE"
    assert ef.fuse(claim(), recs, CFG, groups={"storm_report"})["independent_groups_supporting"] == ["storm_report"]


def test_location_granularity():
    assert ef.location_granularity(claim()) == "local"
    assert ef.location_granularity(claim(display_name="Texas, United States")) == "region"
    assert ef.location_granularity(claim(display_name="Pearl River County, Mississippi, United States")) == "county"
    assert ef.location_granularity(claim(ambiguity_status="provided")) == "provided"
    assert ef.location_granularity(claim(latitude=None)) == "unknown"


def test_load_claims_overlays_rerun_without_touching_sources(tmp_path):
    main = [claim(claim_id="1", category="severe_weather", verdict="Not verifiable using integrated sources"),
            claim(claim_id="2", category="wildfire", verdict="Supported")]
    rerun = [claim(claim_id="1", category="severe_weather", verdict="Inconclusive"),
             claim(claim_id="2", category="wildfire", verdict="Inconclusive")]
    paths.atomic_write_jsonl(tmp_path / "claim_verification.jsonl", main)
    paths.atomic_write_jsonl(tmp_path / "claim_verification_v2.jsonl", rerun)
    before = (tmp_path / "claim_verification.jsonl").read_bytes()
    out = ef.load_claims(tmp_path)
    assert [r["verdict"] for r in out] == ["Inconclusive", "Supported"]
    assert (tmp_path / "claim_verification.jsonl").read_bytes() == before


def test_config_hash_changes_with_thresholds():
    alt = dict(CFG, thresholds=dict(CFG["thresholds"], supported=0.9))
    alt.pop("config_hash")
    assert experiment_tracking.config_hash(alt) != CFG["config_hash"]
    assert ef.fuse(claim(), [obs(distance=10, hours=20)], dict(alt, config_hash="x"))["verdict"] != "SUPPORTED"


# ------------------------------------------------------- parallel execution
def _double(rec):
    if rec.get("boom"):
        raise ValueError("bad record")
    return {"claim_id": rec["claim_id"], "value": rec["n"] * 2}


def test_partition_is_deterministic_and_complete():
    items = [{"claim_id": f"c{i}"} for i in range(200)]
    a = parallel_runner.partition(items, 7)
    b = parallel_runner.partition(list(reversed(items)), 7)
    assert [sorted(r["claim_id"] for r in p) for p in a] == [sorted(r["claim_id"] for r in p) for p in b]
    assert sum(len(p) for p in a) == 200 and all(a)


def test_parallel_workers_write_disjoint_files_and_merge(tmp_path):
    items = fx.items(120)
    stats = parallel_runner.run_parallel(fx.fuse_synthetic, items, tmp_path / "parts", workers=2, n_partitions=4)
    assert stats["written"] == 120 and stats["failed"] == 0
    files = sorted((tmp_path / "parts").glob("part-*.jsonl"))
    ids = [[r["claim_id"] for r in paths.read_jsonl(f)] for f in files]
    assert len(files) == 4 and not set(ids[0]) & set(ids[1])
    agg = parallel_runner.aggregate(tmp_path / "parts", tmp_path / "merged.jsonl")
    merged = paths.read_jsonl(tmp_path / "merged.jsonl")
    assert agg["records"] == 120 and len({r["claim_id"] for r in merged}) == 120


def test_resume_after_interruption_skips_finished_and_repairs_truncation(tmp_path):
    items = [{"claim_id": f"c{i}", "n": i} for i in range(50)]
    parallel_runner.run_parallel(_double, items[:20], tmp_path, workers=1, n_partitions=1)
    part = parallel_runner.part_path(tmp_path, 0)
    with open(part, "a") as fh:
        fh.write('{"claim_id": "c20", "val')                      # killed mid-record
    stats = parallel_runner.run_parallel(_double, items, tmp_path, workers=1, n_partitions=1)
    assert stats["skipped_done"] == 20 and stats["written"] == 30
    rows = paths.read_jsonl(part)
    assert len(rows) == 50 and len({r["claim_id"] for r in rows}) == 50
    assert all(line.endswith("}") for line in part.read_text().splitlines())


def test_failed_records_are_logged_and_retried(tmp_path):
    items = [{"claim_id": "a", "n": 1}, {"claim_id": "b", "n": 2, "boom": True}, {"claim_id": "c", "n": 3}]
    stats = parallel_runner.run_parallel(_double, items, tmp_path, workers=1, n_partitions=1)
    assert (stats["written"], stats["failed"]) == (2, 1)
    failed = paths.read_jsonl(tmp_path / "part-0000.failed.jsonl")
    assert failed[0]["claim_id"] == "b" and "bad record" in failed[0]["error"]
    items[1].pop("boom")
    stats = parallel_runner.run_parallel(_double, items, tmp_path, workers=1, n_partitions=1)
    assert (stats["written"], stats["failed"], stats["skipped_done"]) == (1, 0, 2)
    assert not (tmp_path / "part-0000.failed.jsonl").exists()


def test_aggregate_drops_duplicate_ids(tmp_path):
    paths.atomic_write_jsonl(tmp_path / "part-0000.jsonl", [{"claim_id": "a", "v": 1}, {"claim_id": "b", "v": 1}])
    paths.atomic_write_jsonl(tmp_path / "part-0001.jsonl", [{"claim_id": "a", "v": 2}])
    agg = parallel_runner.aggregate(tmp_path, tmp_path / "out.jsonl")
    assert agg == {"records": 2, "duplicates_dropped": 1, "failed_pending": 0, "output": str(tmp_path / "out.jsonl")}
    assert {r["claim_id"]: r["v"] for r in paths.read_jsonl(tmp_path / "out.jsonl")} == {"a": 1, "b": 1}


def test_single_array_task_processes_only_its_partition(tmp_path):
    items = [{"claim_id": f"c{i}", "n": i} for i in range(40)]
    parallel_runner.run_parallel(_double, items, tmp_path, n_partitions=4, only_partition=2)
    assert [p.name for p in tmp_path.glob("part-*.jsonl")] == ["part-0002.jsonl"]


# ------------------------------------------------------------------- dedup
def test_exact_near_and_repost_detection():
    texts = ["FLASH FLOOD WARNING for Val Verde County, TX until 1:30 AM CDT. https://t.co/a",
             "@nws flash flood warning for val verde county, tx until 1:30 am cdt!! https://t.co/b",
             "FLASH FLOOD WARNING for Val Verde County, TX until 2:45 AM CDT.",
             "Wildfire smoke is drifting over Reno this afternoon, air quality is poor",
             "RT @someone: Wildfire near Malibu"]
    stats, labels = dedup.analyze([str(i) for i in range(5)], texts)
    assert labels["exact"][0] == labels["exact"][1] != labels["exact"][2]
    assert labels["near"][2] == labels["near"][0] and labels["near"][3] != labels["near"][0]
    assert stats["exact"]["redundant_posts"] == 1 and stats["near"]["redundant_posts"] == 2
    assert stats["reposts"] == 1 and stats["duplicate_ids"] == 0


def test_dedup_handles_empty_and_tiny_inputs():
    stats, labels = dedup.analyze(["a", "a"], ["", "ok"])
    assert stats["empty_text"] == 1 and stats["duplicate_ids"] == 1 and len(labels["near"]) == 2


# ----------------------------------------------------- graph and clustering
def _fused(cid, lat, lon, day, verdict="SUPPORTED", cat="flood", oid="o1", relation="supports"):
    return {"claim_id": cid, "category": cat, "verdict": verdict, "heuristic_evidence_score": 0.7,
            "pipeline_verdict": "Inconclusive", "latitude": lat, "longitude": lon, "event_date": day,
            "display_name": "Town", "location_granularity": "local",
            "evidence": [{"observation_id": oid, "source": "NWS", "independence_group": "storm_report",
                          "relation": relation, "distance_km": 1.0, "record_score": 0.8}] if oid else []}


def test_events_cluster_in_space_and_time():
    rows = [_fused("a", 30.78, -89.61, "2025-06-01"), _fused("b", 30.80, -89.60, "2025-06-03"),
            _fused("c", 30.79, -89.62, "2025-08-20"),               # same place, 11 weeks later
            _fused("d", 40.68, -73.94, "2025-06-01"),               # same day, 1,700 km away
            _fused("e", 30.78, -89.61, "2025-06-01", cat="wildfire"),
            _fused("f", None, None, "2025-06-01")]
    ev = evidence_graph.cluster_events(rows)
    assert ev["a"] == ev["b"] and len({ev["a"], ev["c"], ev["d"], ev["e"]}) == 4 and "f" not in ev
    assert ev["c"].startswith("flood:single:")


def test_graph_shares_observations_traces_and_finds_mixed_outcomes():
    rows = [_fused("a", 30.78, -89.61, "2025-06-01"), _fused("b", 30.80, -89.60, "2025-06-02"),
            _fused("c", 30.79, -89.62, "2025-06-02", verdict="INSUFFICIENT_EVIDENCE", oid=None)]
    g = evidence_graph.build(rows)
    s = evidence_graph.summarize(g)
    assert s["nodes"]["observation"] == 1 and s["observations_shared_by_multiple_claims"] == 1
    assert s["events"] == 1 and s["events_with_conflicting_outcomes"] == {"mixed_support": 1}
    t = evidence_graph.trace(g, "a")
    assert t["event"]["n_claims"] == 3 and t["observations"][0]["shared_with_other_claims"] == 1
    assert t["observations"][0]["relation"] == "supports" and evidence_graph.trace(g, "zzz") is None
    sub = evidence_graph.event_subgraph(g, t["event"]["id"])
    assert {"claim:a", "claim:b", "claim:c", "obs:o1", "source:storm_report"} <= set(sub.nodes)


def test_graph_round_trips_through_json(tmp_path):
    g = evidence_graph.build([_fused("a", 30.78, -89.61, "2025-06-01"), _fused("b", 30.8, -89.6, "2025-06-02")])
    evidence_graph.save(g, tmp_path / "g.json")
    g2 = evidence_graph.load(tmp_path / "g.json")
    assert set(g2.nodes) == set(g.nodes) and g2.number_of_edges() == g.number_of_edges()
    assert evidence_graph.trace(g2, "a")["observations"]


# -------------------------------------------------------------- evaluation
def _review(cid, r1="", r2="", adj=""):
    return {"claim_id": cid, "reviewer1_verdict": r1, "reviewer2_verdict": r2, "adjudicated_verdict": adj}


def test_gold_labels_need_two_agreeing_reviewers_or_adjudication():
    rows = [_review("1", "supported", "supported"), _review("2", "supported"), _review("3", "supported", "insufficient"),
            _review("4", "supported", "insufficient", "partially_supported"), _review("5", "unclear", "unclear"),
            _review("6")]
    assert se.gold_labels(rows) == {"1": "SUPPORTED", "4": "PARTIALLY_SUPPORTED"}
    with pytest.raises(ValueError):
        se.gold_labels([_review("7", "definitely true", "supported")])


def test_agreement_blocked_without_labels_and_kappa_value():
    blocked = se.agreement([_review("1"), _review("2", "supported")])
    assert blocked["status"].startswith("blocked") and "cohen_kappa" not in blocked
    a = ["SUPPORTED"] * 20 + ["SUPPORTED"] * 5 + ["INSUFFICIENT_EVIDENCE"] * 10 + ["INSUFFICIENT_EVIDENCE"] * 15
    b = ["SUPPORTED"] * 20 + ["INSUFFICIENT_EVIDENCE"] * 5 + ["SUPPORTED"] * 10 + ["INSUFFICIENT_EVIDENCE"] * 15
    assert se.cohen_kappa(a, b) == pytest.approx(0.4, abs=1e-9)        # textbook 2x2 example (po .7, pe .5)
    assert se.cohen_kappa(a, a) == 1.0


def test_classification_metrics_and_rates():
    gold = ["SUPPORTED", "SUPPORTED", "INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE", "UNVERIFIABLE"]
    pred = ["SUPPORTED", "INSUFFICIENT_EVIDENCE", "SUPPORTED", "INSUFFICIENT_EVIDENCE", "UNVERIFIABLE"]
    m = se.classification_metrics(gold, pred)
    assert m["accuracy"] == 0.6 and m["per_class"]["SUPPORTED"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5,
                                                                    "support": 2}
    assert m["macro_f1"] == pytest.approx((0.5 + 0.5 + 1.0) / 3, abs=1e-3)
    assert m["confusion_matrix"]["SUPPORTED"]["INSUFFICIENT_EVIDENCE"] == 1
    rates = se.binary_rates(gold, pred)
    assert rates["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-3) and rates["recall"] == 0.5


def test_bootstrap_and_wilson_intervals():
    gold = ["SUPPORTED"] * 30 + ["UNVERIFIABLE"] * 30
    pred = ["SUPPORTED"] * 24 + ["UNVERIFIABLE"] * 36
    acc = lambda g, p: sum(a == b for a, b in zip(g, p)) / len(g)  # noqa: E731
    ci = se.bootstrap_ci(gold, pred, acc, n_boot=400, seed=1)
    assert ci == se.bootstrap_ci(gold, pred, acc, n_boot=400, seed=1)          # deterministic for a seed
    assert ci[0] < 0.9 < ci[1] and se.bootstrap_ci(["a"], ["a"], acc) is None
    lo, hi = se.wilson_interval(126, 235)
    assert lo == pytest.approx(0.472, abs=0.002) and hi == pytest.approx(0.599, abs=0.002)
    assert se.wilson_interval(0, 0) is None


def test_evaluate_reports_nothing_without_gold_labels():
    out = se.evaluate({}, {"1": "SUPPORTED"})
    assert out == {"status": "blocked: no human gold labels", "n": 0}
    full = se.evaluate({"1": "SUPPORTED", "2": "UNVERIFIABLE"}, {"1": "SUPPORTED", "2": "SUPPORTED", "3": "SUPPORTED"},
                       {"1": 0.9, "2": 0.6})
    assert full["n"] == 2 and full["accuracy"] == 0.5 and full["abstention_rate"] == 0.0
    assert full["calibration_diagnostic"]["brier"] == pytest.approx((0.01 + 0.36) / 2, abs=1e-4)
    assert full["coverage_accuracy"][0]["coverage"] == 1.0


def test_tracked_review_queue_has_no_invented_labels():
    rows = se.load_reviews()
    info = se.agreement(rows)                     # raises on any label outside the documented set
    assert info["gold_labels"] <= info["labelled_by_both"] + info["adjudicated"]
    assert "pipeline_verdict_machine_only" in rows[0]      # machine output stays in its own column


def test_event_holdout_has_no_event_or_text_leakage():
    events = {f"c{i}": f"e{i // 10}" for i in range(200)}
    hashes = {f"c{i}": f"h{i}" for i in range(200)}
    hashes["c5"] = hashes["c150"] = "same-text"                    # one post copied into two events
    split = se.event_holdout(sorted(events), events, test_fraction=0.2, seed=3, text_hashes=hashes)
    leak = se.leakage(split, events, hashes)
    assert leak == {"overlapping_ids": 0, "shared_events": 0, "duplicate_texts_across_split": 0}
    assert 20 <= len(split["test"]) <= 44 and len(split["train"]) + len(split["test"]) == 200
    assert split == se.event_holdout(sorted(events), events, test_fraction=0.2, seed=3, text_hashes=hashes)


def test_leakage_check_detects_a_random_split():
    events = {f"c{i}": f"e{i // 10}" for i in range(100)}
    ids = sorted(events)
    leak = se.leakage({"train": ids[::2], "test": ids[1::2]}, events)
    assert leak["shared_events"] == 10


def test_temporal_holdout_orders_by_date():
    dates = {f"c{i}": f"2025-06-{i + 1:02d}" for i in range(10)}
    split = se.temporal_holdout(dates, test_fraction=0.3)
    assert split["cutoff"] == "2025-06-08" and split["test"] == ["c7", "c8", "c9"]
    assert max(dates[c] for c in split["train"]) < min(dates[c] for c in split["test"])


def test_experiments_a_to_g_on_fixtures():
    claims, live = [], {}
    for i in range(12):
        rec, records = fx.synthetic_claim(i)
        claims.append(rec)
        live[rec["claim_id"]] = {"records": [r.to_dict() for r in records]}
    claims.append(claim(claim_id="noloc", latitude=None))
    stores = {"det_store": {}, "floodnet": {}, "units": {}, "live": live}
    posts = {c["claim_id"]: {"llm_stance": "asserts_event", "llm_misinfo_risk": "low"} for c in claims}
    preds, scores = se.run_experiments(claims, stores, CFG, posts)
    assert set(preds) == set(se.EXPERIMENTS) and all(len(v) == 13 for v in preds.values())
    assert preds["A_text_only"]["noloc"] == "SUPPORTED"                 # text alone cannot tell
    assert preds["B_text_geo"]["noloc"] == preds["G_full_fusion"]["noloc"] == "INSUFFICIENT_EVIDENCE"
    n_sup = lambda k: sum(v == "SUPPORTED" for v in preds[k].values())  # noqa: E731
    assert n_sup("F_all_naive") >= n_sup("G_full_fusion") >= n_sup("D_satellite")
    report = se.experiment_report(preds, scores, gold={})
    assert all(r["human_evaluation"]["status"].startswith("blocked") for r in report.values())
    assert "accuracy" not in report["G_full_fusion"]["human_evaluation"]


def test_controls_use_the_same_matcher_on_displaced_claims(tmp_path, monkeypatch):
    a = ea.StormReportAdapter(cache_dir=tmp_path)
    monkeypatch.setattr(a, "day_reports", lambda day, **k: [_lsr("FLASH FLOOD", 34.05, -118.70)]
                        if day == date(2025, 6, 10) else [])
    claims = [claim(claim_id=str(i), category="flood", original_claim="flooding now") for i in range(4)]
    out = se.run_controls(claims, adapter=a)
    monkeypatch.undo()
    rates = {k: v["matched"] for k, v in out["match_rate"].items()}
    assert rates == {"true": 4, "wrong_place": 0, "wrong_time": 0} and out["claims"] == 4


# ------------------------------------------- manifest, privacy, budget, runs
def test_manifest_flags_text_and_personal_fields(tmp_path):
    (tmp_path / "processed").mkdir()
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "processed" / "x_raw_candidates.csv").write_text("post_id,text,author_id\n1,hello,99\n2,hi,98\n")
    (tmp_path / "evaluation" / "summary.csv").write_text("verdict,claims\nSUPPORTED,3\n")
    (tmp_path / "processed" / "claims.jsonl").write_text('{"claim_id": "1", "original_claim": "x"}\n')
    m = manifest.build(tmp_path)
    by = {f["path"]: f for f in m["files"]}
    raw = by["processed/x_raw_candidates.csv"]
    assert raw["rows"] == 2 and raw["contains_post_text"] and raw["personal_columns"] == ["author_id"]
    assert raw["origin"] == "LIVE_API" and not raw["shareable"] and len(raw["sha256"]) == 64
    assert by["evaluation/summary.csv"]["shareable"] and by["processed/claims.jsonl"]["contains_post_text"]
    (tmp_path / "evaluation" / "summary.csv").write_text("verdict,claims\nSUPPORTED,4\n")
    assert manifest.changed_files(manifest.build(tmp_path), m) == {"added": [], "removed": [],
                                                                    "modified": ["evaluation/summary.csv"]}


def test_synthetic_data_is_labelled_synthetic():
    assert manifest.classify("wildfire_claims.csv")[0] == "SYNTHETIC"
    assert manifest.classify("week3_location_test_synthetic.csv")[0] == "SYNTHETIC"
    assert fx.synthetic_claim(1)[0]["data_origin"] == "SYNTHETIC_BENCHMARK"
    assert fx.synthetic_claim(1)[0]["original_claim"].startswith("SYNTHETIC")


def test_pseudonyms_are_stable_keyed_and_irreversible():
    a = privacy.pseudonymize("12345", salt=b"k1")
    assert a == privacy.pseudonymize("12345", salt=b"k1") != privacy.pseudonymize("12345", salt=b"k2")
    assert "12345" not in a and privacy.pseudonymize("", salt=b"k1") == ""
    assert privacy.generalize(40.68343, -73.94125) == (40.7, -73.9)


def test_secret_scanner_and_redaction():
    token = "AAAAAAAAAAAAAAAAAAAAA" + "b" * 60
    text = f"X_BEARER_TOKEN={token}\nFIRMS_MAP_KEY=\nUSGS_API_KEY=CHANGE_ME_your_key_here_1234\n"
    hits = privacy.scan_text(text)
    assert {h["pattern"] for h in hits} == {"x_bearer_token", "assigned_credential"} and {h["line"] for h in hits} == {1}
    assert token not in privacy.redact(f"request failed for {token}")
    assert privacy.scan_text("postgresql://user:pass@host:5432/db") == []      # documented placeholder


def test_repository_has_no_committable_secrets():
    assert privacy.scan_for_secrets() == []
    ignored = lambda p: subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT).returncode == 0  # noqa: E731
    assert ignored(".env") and ignored("data/processed/x_llm_annotated.csv") and ignored("hpc/cluster.env")
    assert ignored("data/.pseudonym_salt") and ignored("data/raw/x")


def test_public_export_contains_no_ids_or_exact_coordinates():
    rows = [_fused("1984386144101155273", 40.68343, -73.94125, "2025-10-30"),
            _fused("1984358324419301719", 40.69111, -73.95555, "2025-10-30")]
    text = json.dumps(privacy.public_events_geojson(evidence_graph.build(rows)))
    assert "1984386144101155273" not in text and "40.68343" not in text and "40.7" in text
    lonely = privacy.public_events_geojson(evidence_graph.build(rows[:1]))
    assert lonely["features"] == []                    # a single claim is not published as an event


def test_budget_guard_refuses_until_a_budget_is_approved(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.json"
    monkeypatch.delenv("X_BUDGET_USD", raising=False)
    monkeypatch.delenv("X_COST_PER_POST_USD", raising=False)
    assert collection_budget.authorize(10, ledger)[0] is False
    monkeypatch.setenv("X_BUDGET_USD", "25")
    assert collection_budget.authorize(5000, ledger)[0] is True
    assert collection_budget.authorize(5001, ledger)[0] is False
    collection_budget.record("pilot", 1000, ledger)
    s = collection_budget.status(ledger)
    assert (s["spent_usd"], s["remaining_usd"], s["posts_affordable"]) == (5.0, 20.0, 4000)
    assert collection_budget.authorize(4001, ledger)[0] is False


def test_paid_pilot_is_blocked_without_confirmation_or_budget(monkeypatch):
    import week7_collection_plan as wcp
    monkeypatch.delenv("X_BUDGET_USD", raising=False)
    assert "confirm" in wcp.execute_pilot({"items": []}, 50, confirm=False)["error"]
    assert "budget guard" in wcp.execute_pilot({"items": []}, 50, confirm=True)["error"]


def test_experiment_tracking_records_success_and_failure(tmp_path):
    with experiment_tracking.track("unit", config={"a": 1}, seed=7, runs_dir=tmp_path) as run:
        run["results"] = {"x": 1}
    with pytest.raises(RuntimeError):
        with experiment_tracking.track("unit_fail", runs_dir=tmp_path):
            raise RuntimeError("boom")
    runs = {r["experiment"]: r for r in experiment_tracking.list_runs(tmp_path)}
    ok = runs["unit"]
    assert ok["status"] == "completed" and ok["seed"] == 7 and ok["results"] == {"x": 1}
    assert {"commit", "dirty"} <= set(ok["git"]) and ok["hardware"]["cpu_count"] and ok["wall_seconds"] >= 0
    assert ok["config_hash"] == experiment_tracking.config_hash({"a": 1})
    assert runs["unit_fail"]["status"] == "failed" and "boom" in runs["unit_fail"]["error"]


# ------------------------------------------------------------------ aerial
def _exif_image(path, gps=True):
    from PIL import Image
    import numpy as np
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (120, 160, 3), dtype="uint8"))
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x0132] = "TestCam", "X1", "2025:06:10 15:30:00"
    if gps:
        exif[0x8825] = {1: "N", 2: (34.0, 2.0, 24.0), 3: "W", 4: (118.0, 41.0, 24.0), 5: 0, 6: 120.0}
    im.save(path, exif=exif, quality=95)


def test_aerial_metadata_quality_footprint_and_evidence(tmp_path):
    import aerial
    _exif_image(tmp_path / "a.jpg")
    _exif_image(tmp_path / "b.jpg", gps=False)
    rows = aerial.ingest(tmp_path, provider="test collaborator", licence="CC-BY", manifest=tmp_path / "m.jsonl")
    a, b = rows
    assert a["latitude"] == pytest.approx(34.04, abs=1e-6) and a["longitude"] == pytest.approx(-118.69, abs=1e-6)
    assert a["altitude_m"] == 120.0 and a["captured_at"] == "2025-06-10T15:30:00" and a["camera"] == "TestCam X1"
    assert a["quality"]["usable"] and len(a["sha256"]) == 64 and "unverified" in a["provenance"]["authenticity"]
    ring = a["footprint"]["coordinates"][0]
    assert ring[0] == ring[-1] and ring[0][0] < -118.69 < ring[1][0]
    assert 150 < a["footprint"]["ground_resolution_m"] * 160 < 200          # ~180 m swath at 120 m altitude
    ev = aerial.to_evidence(a, claim())
    assert ev.relation == "neutral" and ev.independence_group == "aerial_imagery" and ev.distance_km < 2
    assert b["has_gps"] is False and b["footprint"] is None and aerial.to_evidence(b, claim()) is None
    assert ef.fuse(claim(), [ev], CFG)["verdict"] == "INSUFFICIENT_EVIDENCE"   # an unreviewed image decides nothing


def test_aerial_flags_blurred_images(tmp_path):
    import aerial
    from PIL import Image
    Image.new("RGB", (160, 120), (128, 128, 128)).save(tmp_path / "flat.jpg")
    q = aerial.quality(tmp_path / "flat.jpg")
    assert q["flags"] == ["blurred"] and not q["usable"]


# ------------------------------------------------------- NLP, smoke, HPC
def test_spacy_runner_extracts_locations_and_rejects_unknown_models():
    import nlp_batch
    r = nlp_batch.Runner("spacy_sm")
    out = r.locations(["Wildfire burning near Malibu, California tonight", "nothing here"])
    assert "Malibu" in out[0] and out[1] == [] and r.device == "cpu"
    with pytest.raises(ValueError):
        nlp_batch.Runner("gpt-9")
    with pytest.raises(ValueError):
        r.embed(["x"])


def test_offline_smoke_test_passes():
    import smoke_test
    result = smoke_test.run(records=60, workers=2, device="cpu")
    assert result["ok"], [s for s in result["stages"] if not s["ok"]]
    assert result["data"] == "SYNTHETIC_BENCHMARK" and len(result["stages"]) == 10


def test_benchmark_functions_measure_real_work(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import run_benchmarks as rb
    monkeypatch.setattr(paths, "SCRATCH", tmp_path)
    rows = rb.bench_fusion([150], [1])
    assert rows[0]["written"] == 150 and rows[0]["records_per_second"] > 0 and rows[0]["speedup_vs_1_worker"] == 1.0
    assert rows[0]["data"] == "SYNTHETIC_BENCHMARK fixtures" and not list(tmp_path.iterdir())
    d = rb.bench_distance(300)
    assert d["max_relative_difference"] < 0.01 and d["vectorized_haversine_pairs_per_second"] > 0
    too_many = rb.bench_fusion([10], [10 ** 6])
    assert too_many[0]["status"].startswith("skipped")


HPC = ROOT / "hpc"


@pytest.mark.parametrize("script", sorted(p.name for p in HPC.glob("*.sh")) + sorted(p.name for p in HPC.glob("*.sbatch")))
def test_hpc_scripts_parse_and_assume_nothing_site_specific(script):
    assert subprocess.run(["bash", "-n", str(HPC / script)], capture_output=True).returncode == 0
    text = (HPC / script).read_text()
    for forbidden in ("#SBATCH --partition", "#SBATCH --account", "#SBATCH --gres", "/Users/", "/home/"):
        assert forbidden not in text
    if script.endswith(".sbatch"):
        assert "common.sh" in text and "evidence_enrich" not in text        # compute jobs never download


def test_hpc_pipeline_dry_run_chains_dependencies(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM")}
    out = subprocess.run(["bash", str(HPC / "submit_pipeline.sh"), "--dry-run", "--with-gpu"], capture_output=True,
                         text=True, env=env)
    assert out.returncode == 0, out.stderr
    cmds = [l for l in out.stderr.splitlines() if l.startswith("sbatch")]
    order = ["00_validate_env", "01_cpu_smoke", "10_nlp_batch", "20_fusion_array", "30_aggregate", "40_evaluate"]
    assert [c.rsplit("/", 1)[-1].replace(".sbatch", "") for c in cmds] == order
    for prev, cmd in zip(order, cmds[1:]):
        assert f"--dependency=afterok:<jobid:{prev}>" in cmd
    assert "--array=0-7%4" in cmds[3] and "--dependency" not in cmds[0]


def test_new_modules_have_no_machine_specific_paths():
    for p in list((ROOT / "src").glob("*.py")) + list((ROOT / "benchmarks").glob("*.py")) + list(
            (ROOT / "configs").glob("*")) + list((ROOT / "dashboard").glob("*.py")):
        text = p.read_text()
        assert "/Users/" not in text and "C:\\" not in text, p.name
