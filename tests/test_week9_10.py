"""Weeks 9-10 modules: verification outcomes, what-if, dataset audit, controls,
experiment metrics. All tests are offline and use small synthetic inputs."""
from datetime import datetime, timedelta, timezone

import evidence_adapters as ea
import evidence_fusion as ef
import verification_outcomes as vo
import whatif
import firms_controls as fc
import final_experiments as fe
import dataset_audit as da

CFG = ef.load_config()


def rec(**kw):
    base = {"claim_id": "c1", "category": "wildfire", "claim_relevance": "verifiable_claim",
            "latitude": 40.0, "longitude": -100.0, "event_date": "2024-07-01",
            "ambiguity_status": "resolved", "display_name": "Springfield, Sangamon County, Illinois",
            "evidence": {"viirs_status": "ok", "modis_status": "ok"}}
    base.update(kw)
    return base


def fire_record(dist_km=10.0, hours=6.0, lat=40.0, lon=-100.0, rel=None):
    rel = rel if rel is not None else ("supports" if dist_km <= 25 and abs(hours) <= 48 else "neutral")
    return ea.EvidenceRecord(
        source_name="NASA FIRMS", product_id="VIIRS_SNPP_SP", source_reference="firms:1",
        independence_group=vo.SATELLITE_GROUP, family="satellite", relation=rel,
        assertion_addressed="fire", latitude=lat, longitude=lon,
        distance_km=dist_km, time_offset_hours=hours, observation_time="2024-07-01T12:00:00Z",
        retrieved_at="2024-07-02T00:00:00Z")


def test_verdict_supported_by_nearby_detection():
    res = vo.assess(rec(), [fire_record()])
    assert res["verdict"] == "SUPPORTED"
    assert res["outcome"] == "SUPPORTED"
    assert "Strongest:" in res["outcome_explanation"]


def test_empty_firms_result_is_not_contradiction():
    res = vo.assess(rec(evidence={"viirs_status": "ok", "modis_status": "ok"}),
                    [fire_record(dist_km=60.0, rel="neutral")])
    assert res["verdict"] != "CONTRADICTED"
    assert res["outcome"] in ("INSUFFICIENT_EVIDENCE", "SUPPORTED")


def test_no_observations_and_failed_source_is_source_unavailable():
    r = rec(evidence={"viirs_status": "no_coverage", "modis_status": "no_coverage"})
    res = vo.assess(r, [])
    assert res["outcome"] in vo.ABSTAIN
    assert res["outcome"] in ("SOURCE_UNAVAILABLE", "INSUFFICIENT_EVIDENCE", "LOCATION_AMBIGUOUS",
                             "DATE_AMBIGUOUS")


def test_location_ambiguous_claim_reports_ambiguity():
    r = rec(ambiguity_status="ambiguous", latitude="", longitude="", display_name=None)
    res = vo.assess(r, [])
    assert res["outcome"] == "LOCATION_AMBIGUOUS"


def test_thresholds_relabel_without_adding_records():
    records = [fire_record(dist_km=30.0, rel="neutral")]
    out = vo.apply_thresholds(records, 10.0, 48.0)
    assert len(out) == 1 and out[0].relation == "neutral"
    out = vo.apply_thresholds(records, 50.0, 48.0)
    assert len(out) == 1 and out[0].relation == "supports"  # 30 km inside 50 km, 6 h inside 48 h
    out = vo.apply_thresholds(records, 50.0, 4.0)
    assert out[0].relation == "neutral"  # time window now gates it


def test_radius_changes_outcome_via_assess():
    records = [fire_record(dist_km=30.0, rel="neutral")]
    small = vo.assess(rec(), records, radius_km=10.0)
    large = vo.assess(rec(), records, radius_km=50.0)
    assert small["outcome"] != "SUPPORTED"
    assert large["outcome"] == "SUPPORTED"


def test_apply_thresholds_leaves_non_point_records_alone():
    r = fire_record()
    r.latitude = None
    r.distance_km = None
    out = vo.apply_thresholds([r], 5.0, 5.0)
    assert out[0].relation == "supports" and out[0].distance_km is None


def test_explain_mentions_heuristic_score_and_place():
    res = vo.assess(rec(), [fire_record()])
    text = res["outcome_explanation"]
    assert "Heuristic evidence score" in text and "probability" in text
    assert "Springfield" in text


def test_out_of_scope_label_exists():
    assert vo.OUT_OF_SCOPE in vo.LABELS


def test_whatif_move_and_coverage():
    assert whatif.within_cached_coverage(10, 0, 0)
    assert not whatif.within_cached_coverage(40, 0, 0)
    assert not whatif.within_cached_coverage(0, 0, 3)
    lat, lon = whatif.move(40.0, -100.0, north_km=10, east_km=10)
    assert abs(lat - 40.0898) < 0.001 and -100.0 < lon < -99.8  # ~10 km east at lat 40


def test_whatif_near_move_keeps_and_far_move_drops():
    records = [fire_record()]
    near = whatif.assess(rec(), records, north_km=5)
    far = whatif.assess(rec(), records, north_km=500)
    assert near["records_used"] == 1 and near["coverage"].startswith("cached observations")
    assert far["records_used"] == 0 and "outside" in far["coverage"]
    assert far["outcome"] in vo.ABSTAIN


def test_whatif_date_shift_changes_event_date():
    res = whatif.assess(rec(), [fire_record()], shift_days=1)
    assert res["claim"]["event_date"] == "2024-07-02"


def test_whatif_no_coordinates_returns_unmodified():
    r = rec(latitude=None, longitude=None)
    res = whatif.assess(r, [])
    assert res["modified"] is False


def test_whatif_fresh_records_lift_coverage_limit():
    fresh = [fire_record(dist_km=5.0, rel="supports")]
    res = whatif.assess(rec(), [], north_km=500, fresh_records=fresh)
    assert res["records_used"] == 1 and res["outcome"] == "SUPPORTED"
    assert "retrieved for the modified" in res["coverage"]


def test_firms_controls_nearest_and_variants():
    dt = datetime(2024, 7, 1, 12, tzinfo=timezone.utc)
    det = {"latitude": 40.01, "longitude": -100.0, "acq_date": "2024-07-01",
           "acq_time": "1200", "confidence": "h"}
    assert fc.nearest_within_window(40.0, -100.0, dt, [det]) is not None
    late = dict(det, acq_time="0000")  # 12 h before the claim, outside a 1 h window
    assert fc.nearest_within_window(40.0, -100.0, dt, [late], hours=1) is None
    v = fc.variants(40.0, -100.0, dt)
    assert v["wrong_place"][0] != v["true"][0]
    assert v["wrong_year"][2].year == dt.year - 1 or (dt - v["wrong_year"][2]).days >= 300


def test_firms_controls_eligible_and_sample_keys():
    claims = [
        {"claim_id": "a", "category": "wildfire", "claim_relevance": "verifiable_claim",
         "latitude": 1.0, "longitude": 2.0, "published_at": "2024-07-01T00:00:00Z"},
        {"claim_id": "b", "category": "flood", "claim_relevance": "verifiable_claim",
         "latitude": 1.0, "longitude": 2.0, "published_at": "2024-07-01T00:00:00Z"},
        {"claim_id": "c", "category": "wildfire", "claim_relevance": "question",
         "latitude": 1.0, "longitude": 2.0, "published_at": "2024-07-01T00:00:00Z"},
        {"claim_id": "d", "category": "wildfire", "claim_relevance": "verifiable_claim",
         "latitude": "", "longitude": "", "published_at": "2024-07-01T00:00:00Z"},
    ]
    eligible = fc.eligible(claims, "wildfire")
    assert [c["claim_id"] for c in eligible] == ["a"]
    rows = [{"condition": "true", "status": "ok", "nearest_km": 10.0},
            {"condition": "true", "status": "ok", "nearest_km": 40.0},
            {"condition": "true", "status": "no_coverage", "nearest_km": None},
            {"condition": "wrong_place", "status": "ok", "nearest_km": None}]
    table = fc.rate_table(rows)
    assert table["true"]["usable"] == 2 and table["true"]["queried"] == 3
    assert table["true"]["by_radius_km"]["25"]["matched"] == 1
    assert table["wrong_place"]["by_radius_km"]["25"]["matched"] == 0
    keys = fc.sample_keys(eligible * 2, 10, seed=0)
    assert len(keys) == 1


def test_metrics_and_event_class():
    assert fe.event_class("hurricane_maria") == "tropical_cyclone"
    assert fe.event_class("unknown_event") is None
    m = fe._metrics(["wildfire", "wildfire", "flood"], ["wildfire", "flood", "wildfire"], fe.CLASSES)
    assert m["n"] == 3 and 0 < m["accuracy"] < 1
    assert sum(sum(row.values()) for row in m["confusion_matrix"].values()) == 3


def test_load_humaid_missing_returns_none(tmp_path):
    assert fe.load_humaid(path=tmp_path / "missing.csv") is None


def test_run_events_small(tmp_path):
    rows = []
    events = [("ev_a", "wildfire", "wildfire burning near town"),
              ("ev_b", "flood", "hurricane flooding streets"),
              ("ev_c", "earthquake", "earthquake shook the city")]
    for i in range(20):
        for ev, label, text in events:
            rows.append({"id": f"{ev}{i}", "text": text, "event": ev,
                         "label": label, "hash": f"{ev}{i}"})
    out = fe.run_events(rows, seed=0)
    assert out["tweets"] == 60
    assert out["events"] == {"ev_a": 20, "ev_b": 20, "ev_c": 20}
    assert out["split"]["shared_events_between_train_and_test"] == 0
    assert out["split"]["shared_texts_between_train_and_test"] == 0
    assert "tfidf_logreg_event_holdout_test" in out["systems"]
    # holdout sees each event once
    assert set(out["per_event"]) == {"ev_a", "ev_b", "ev_c"}
    assert sum(v["n"] for v in out["per_event"].values()) == 60


def test_dataset_audit_missing_files(tmp_path):
    out = da.audit(processed=tmp_path / "processed", data=tmp_path / "data")
    assert "corpora" in out and out["missing_files"]


def test_dataset_audit_on_real_processed():
    out = da.audit()
    corpora = out["corpora"]
    assert corpora["x_raw_candidates"]["provenance"] == "LIVE_API"
    assert corpora["x_raw_candidates"]["records"] > 8000
    assert corpora["x_annotated"]["label_method"].startswith("machine")
    assert corpora["x_post_ids_tracked_in_git"]["provenance"] == "ID_ONLY"


def test_dashboard_final_pages_exist():
    import dashboard.final as df
    for name in ("overview", "investigate", "results", "limitations"):
        assert callable(getattr(df, name))


def test_verification_map_frame_uses_outcomes_and_real_coordinates():
    import pytest
    import dashboard.mapview as mv
    from dashboard import data as dd
    path = dd.PROCESSED / "fusion_verdicts.jsonl"
    if not path.exists():
        pytest.skip("local corpus (data/processed) is not present")
    df = mv.claims_frame(str(path), dd._mtime(path))
    assert len(df) > 3000 and set(df.outcome) <= set(mv.HEX)
    located = df.dropna(subset=["lat", "lon"])
    assert located.lat.between(-90, 90).all() and located.lon.between(-180, 180).all()
    assert (df.outcome == "CONTRADICTED").sum() == 0


def test_verification_map_radius_changes_outcome_for_a_supported_wildfire():
    import pytest
    import dashboard.mapview as mv
    from dashboard import data as dd
    if not (dd.PROCESSED / "claim_verification.jsonl").exists():
        pytest.skip("local corpus (data/processed) is not present")
    rec, wide = mv._assessment("1972031346072559763", 25)
    _, narrow = mv._assessment("1972031346072559763", 5)
    assert rec is not None and wide["outcome"] == "SUPPORTED" and narrow["outcome"] == "INSUFFICIENT_EVIDENCE"
    assert len(mv._observation_frame(wide)) > 0


def test_map_style_composes_gibs_layers_for_the_requested_day():
    import base64, json
    from datetime import date
    import dashboard.mapview as mv
    from dashboard import satellite_stack as ss
    assert mv.map_style("Dark", None, [], date(2025, 9, 27)) == "dark"
    img, ov = list(ss.IMAGERY)[0], list(ss.OVERLAYS)[0]
    url = mv.map_style("Dark", img, [ov], date(2025, 9, 27))
    style = json.loads(base64.b64decode(url.split(",", 1)[1]))
    tiles = [src["tiles"][0] for src in style["sources"].values()]
    assert sum("gibs.earthdata.nasa.gov" in t and "2025-09-27" in t for t in tiles) == 2
    assert [l["id"] for l in style["layers"]][0] == "base" and style["layers"][-1]["id"] == "labels"


def test_view_bbox_is_ordered_and_bounded():
    import dashboard.mapview as mv
    w, s, e, n = mv.view_bbox(39, -97, 3.4)
    assert -180 <= w < e <= 180 and -85 <= s < n <= 85
    w, s, e, n = mv.view_bbox(47.4, -120.3, 8.5)
    assert e - w < mv.USGS_MAX_SPAN_DEG


def test_claim_columns_count_every_claim_once():
    import pandas as pd
    import dashboard.mapview as mv
    claims = pd.DataFrame({"lon": [-100.2, -100.4, -100.3, -90.1], "lat": [40.2, 40.4, 40.1, 30.5],
                           "outcome": ["SUPPORTED", "INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE", "SUPPORTED"]})
    cols = mv.claim_columns(claims, 1.0)
    assert cols.n.sum() == 4 and sorted(cols.n) == [1, 3]
    big = cols[cols.n == 3].iloc[0]
    assert (big.lon, big.lat) == (-100.5, 40.5) and big.color[:3] == mv._rgb(mv.HEX["INSUFFICIENT_EVIDENCE"])[:3]
    fires = pd.DataFrame({"longitude": [-100.2, -100.21, -90.0], "latitude": [40.2, 40.21, 30.0]})
    assert sorted(mv.fire_columns(fires, 0.5).n) == [1, 2]
    assert mv.cell_size(3.4) == 0.5 and mv.cell_size(9) == 0.03
