import json

import usgs_water as uw
import water_verification as wv
import claim_pipeline as cp


def _ts(sid, code, lat, lon, begin="2000-01-01", end="2030-01-01", stat="00011"):
    return {"monitoring_location_id": sid, "parameter_code": code, "statistic_id": stat, "begin": begin,
            "end": end, "latitude": lat, "longitude": lon}


def _cont(values, start_hour=0):
    return [{"observation_id": f"o{i}", "time": f"2026-11-16T{(start_hour + i) % 24:02d}:00:00+00:00",
             "date": "2026-11-16", "value": v, "unit_of_measure": "ft^3/s", "approval_status": "Provisional"}
            for i, v in enumerate(values)]


def _hist(value, years=10):
    return [{"date": f"{y}-11-{d:02d}", "value": value, "statistic_id": "00003"} for y in range(2014, 2014 + years)
            for d in range(10, 22)]


class FakeClient:
    def __init__(self, series, names, obs, hist=None, fail=None):
        self.series, self.names, self.obs, self.hist, self.fail, self.calls = series, names, obs, hist, fail, []

    def series_in_bbox(self, bbox, codes):
        self.calls.append("series")
        if self.fail:
            raise uw.SourceError(self.fail, "boom")
        return self.series, {}

    def stations(self, ids=None, **kw):
        return [{"monitoring_location_id": i, "monitoring_location_name": self.names[i],
                 "source_url": f"https://waterdata.usgs.gov/monitoring-location/{i[5:]}/"} for i in ids], {}

    def continuous(self, sid, code, time=None):
        self.calls.append(("continuous", sid, code, time))
        return list(self.obs.get(sid, [])), {"url": "u", "retrieved_at": "now"}

    def daily(self, sid, code, start=None, end=None):
        self.calls.append(("daily", sid, code, start, end))
        return [], {"url": "u"}

    def history_for_context(self, sid, code, ev):
        return list(self.hist or []), {}


CLAIM = {"claim_id": "c1", "text": "The Raritan River is rising fast", "latitude": 40.56, "longitude": -74.53,
         "event_date": "2026-11-16", "category": "flood", "water_direction": "rising"}
TODAY = uw.date(2026, 11, 19)
NAMED = {"USGS-01403060": "Raritan River below Calco Dam at Bound Brook NJ"}
OTHER = {"USGS-01403200": "Middle Brook at Bound Brook NJ"}


def test_named_station_rise_is_supported():
    c = FakeClient([_ts("USGS-01403060", "00060", 40.55, -74.55)], NAMED,
                   {"USGS-01403060": _cont([500, 700, 900, 1200])}, hist=_hist(400.0))
    r = wv.verify_water_claim(CLAIM, client=c, today=TODAY)
    assert r["verdict"] == "Supported" and r["hydrologic_relevance"] == "named_waterbody_match"
    assert r["station_id"] == "USGS-01403060" and r["unit"] == "ft^3/s" and r["measurements"]
    assert any("does not by itself prove flooding" in l for l in r["limitations"])
    assert r["historical_context"]["status"] == "ok"


def test_proximity_only_station_is_capped_inconclusive():
    c = FakeClient([_ts("USGS-01403200", "00060", 40.56, -74.54)], OTHER,
                   {"USGS-01403200": _cont([100, 200, 300, 400])}, hist=_hist(50.0))
    r = wv.verify_water_claim(CLAIM, client=c, today=TODAY)
    assert r["verdict"] == "Inconclusive" and "capped at Inconclusive" in r["explanation"]


def test_named_station_steady_normal_contradicts_rise():
    c = FakeClient([_ts("USGS-01403060", "00060", 40.55, -74.55)], NAMED,
                   {"USGS-01403060": _cont([500, 501, 500, 499])},
                   hist=[{"date": f"{y}-11-{d:02d}", "value": float(300 + 20 * d), "statistic_id": "00003"}
                         for y in range(2014, 2024) for d in range(10, 22)])
    r = wv.verify_water_claim(CLAIM, client=c, today=TODAY)
    assert r["verdict"] == "Contradicted"


def test_no_station_is_insufficient_not_contradicted():
    r = wv.verify_water_claim(CLAIM, client=FakeClient([], {}, {}), today=TODAY)
    assert r["verdict"] == "Insufficient evidence" and "not evidence" in r["explanation"]


def test_inactive_series_ignored():
    c = FakeClient([_ts("USGS-01403060", "00060", 40.55, -74.55, begin="1923-01-01", end="1930-01-01"),
                    _ts("USGS-01403060", "00065", 40.55, -74.55, begin=None, end=None, stat=None)], NAMED, {})
    r = wv.verify_water_claim(CLAIM, client=c, today=TODAY)
    assert r["verdict"] == "Insufficient evidence" and "none recorded" in r["explanation"]


def test_station_without_data_in_window():
    c = FakeClient([_ts("USGS-01403060", "00060", 40.55, -74.55)], NAMED, {"USGS-01403060": []})
    r = wv.verify_water_claim(CLAIM, client=c, today=TODAY)
    assert r["verdict"] == "Insufficient evidence"


def test_api_failure_is_insufficient():
    r = wv.verify_water_claim(CLAIM, client=FakeClient([], {}, {}, fail="network_error"), today=TODAY)
    assert r["verdict"] == "Insufficient evidence" and r["source_status"] == "network_error"


def test_future_and_missing_coordinates():
    assert wv.verify_water_claim(dict(CLAIM, event_date="2027-01-01"), client=FakeClient([], {}, {}),
                                 today=TODAY)["verdict"] == "Insufficient evidence"
    assert wv.verify_water_claim(dict(CLAIM, latitude=None), client=FakeClient([], {}, {}),
                                 today=TODAY)["verdict"] == "Insufficient evidence"


def test_old_event_uses_daily_values():
    c = FakeClient([_ts("USGS-01403060", "00060", 40.55, -74.55)], NAMED, {})
    wv.verify_water_claim(dict(CLAIM, event_date="2015-03-01"), client=c, today=TODAY)
    assert any(isinstance(x, tuple) and x[0] == "daily" for x in c.calls)
    assert not any(isinstance(x, tuple) and x[0] == "continuous" for x in c.calls)


def test_drought_low_flow_supported_with_limitation():
    c = FakeClient([_ts("USGS-01403060", "00060", 40.55, -74.55)], NAMED,
                   {"USGS-01403060": _cont([20, 19, 18, 18])}, hist=_hist(400.0))
    r = wv.verify_water_claim(dict(CLAIM, text="Raritan River nearly dry", category="drought",
                                   water_direction="falling"), client=c, today=TODAY)
    assert r["verdict"] == "Supported"
    assert any("not an official drought classification" in l for l in r["limitations"])


def test_waterbody_extraction_skips_towns():
    assert wv.named_waterbodies("The Raritan River is rising in Bound Brook") == [("raritan", "river")]
    assert wv.hydrologic_relevance({"monitoring_location_name": "Raritan R at Manville NJ"},
                                   [("raritan", "river")]) == "named_waterbody_match"
    assert wv.hydrologic_relevance({"monitoring_location_name": "Millstone River at Blackwells Mills NJ"},
                                   [("raritan", "river")]) == "proximity_only"


def test_pipeline_routes_and_resumes(tmp_path):
    import csv
    inp, out = tmp_path / "in.csv", tmp_path / "out.jsonl"
    rows = [{"post_id": "1", "text": "Hurricane slamming Tampa now", "created_at": "2024-10-09T12:00:00Z",
             "llm_is_hazard_claim": "true", "llm_hazard_type": "hurricane"},
            {"post_id": "2", "text": "Is there a flood?", "created_at": "2024-10-09T12:00:00Z",
             "llm_is_hazard_claim": "true", "llm_hazard_type": "flood"},
            {"post_id": "3", "text": "Raritan River rising fast", "created_at": "2026-11-16T12:00:00Z",
             "llm_is_hazard_claim": "true", "llm_hazard_type": "flood", "latitude": "40.56", "longitude": "-74.53"}]
    with open(inp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[2]))
        w.writeheader()
        w.writerows(rows)
    c = FakeClient([_ts("USGS-01403060", "00060", 40.55, -74.55)], NAMED,
                   {"USGS-01403060": _cont([500, 700, 900, 1200])}, hist=_hist(400.0))
    s = cp.run(inp, out, limit=2, usgs_client=c, today=TODAY)
    assert s["processed"] == 2
    s = cp.run(inp, out, usgs_client=c, today=TODAY)
    assert s["processed"] == 1
    recs = {r["claim_id"]: r for r in map(json.loads, out.read_text().splitlines())}
    # hurricane now routes to Open-Meteo weather verification; with no resolved
    # location in this fixture it returns Insufficient evidence (not "Not verifiable")
    assert recs["1"]["verdict"] == "Insufficient evidence"
    assert recs["2"]["verdict"] == "Not verifiable using integrated sources"
    assert recs["3"]["verdict"] == "Supported" and recs["3"]["evidence"]["station_id"] == "USGS-01403060"
    assert all(r["review_status"] == "pending" for r in recs.values())


def test_pipeline_wildfire_without_key_is_insufficient():
    r = cp.verify_post({"post_id": "9", "text": "Wildfire burning near Malibu right now",
                        "created_at": "2025-01-08T12:00:00Z", "llm_hazard_type": "wildfire",
                        "latitude": 34.03, "longitude": -118.78}, firms_enabled=False)
    assert r["category"] == "wildfire" and r["verdict"] == "Insufficient evidence"


def test_outside_usgs_coverage_skips_api():
    c = FakeClient([], {}, {})
    r = wv.verify_water_claim(dict(CLAIM, latitude=18.1, longitude=-77.3), client=c, today=TODAY)   # Jamaica
    assert r["verdict"] == "Insufficient evidence" and r["source_status"] == "outside_coverage" and not c.calls
    assert uw.in_usgs_coverage(40.56, -74.53) and uw.in_usgs_coverage(61.2, -149.9) and uw.in_usgs_coverage(18.4, -66.1)
    assert not uw.in_usgs_coverage(13.08, 80.27)    # Chennai


class QuotaClient(FakeClient):
    def __init__(self, fails, *a, **k):
        super().__init__(*a, **k)
        self.fails = fails

    def series_in_bbox(self, bbox, codes):
        if self.fails:
            self.fails -= 1
            raise uw.QuotaExhausted(1779, "u")
        return super().series_in_bbox(bbox, codes)


def _one_row_csv(tmp_path):
    import csv
    inp = tmp_path / "in.csv"
    row = {"post_id": "3", "text": "Raritan River rising fast", "created_at": "2026-11-16T12:00:00Z",
           "llm_is_hazard_claim": "true", "llm_hazard_type": "flood", "latitude": "40.56", "longitude": "-74.53"}
    with open(inp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    return inp


def test_pipeline_waits_out_quota_then_retries(tmp_path):
    c = QuotaClient(1, [_ts("USGS-01403060", "00060", 40.55, -74.55)], NAMED,
                    {"USGS-01403060": _cont([500, 700, 900, 1200])}, hist=_hist(400.0))
    slept = []
    s = cp.run(_one_row_csv(tmp_path), tmp_path / "o.jsonl", usgs_client=c, today=TODAY, sleep=slept.append)
    assert s["event"] == "finish" and s["verdicts"] == {"Supported": 1} and slept == [1784]


def test_pipeline_stops_on_quota_without_writing(tmp_path):
    c = QuotaClient(5, [], NAMED, {})
    out = tmp_path / "o.jsonl"
    s = cp.run(_one_row_csv(tmp_path), out, usgs_client=c, today=TODAY, wait_on_quota=False)
    assert s["event"] == "paused_on_quota" and s["processed"] == 0
    assert not out.exists() or out.read_text() == ""
