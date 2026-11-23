"""USGS connector tests against sanitized fixtures captured from the live
OGC API v1 (tests/fixtures/usgs/, retrieved 2026-11-19)."""
import json
from pathlib import Path

import pytest
import requests

import http_utils
import usgs_water as uw

FIX = Path(__file__).parent / "fixtures" / "usgs"


def load(name):
    return json.loads((FIX / name).read_text())


class Resp:
    def __init__(self, status=200, payload=None, text="", headers=None):
        self.status_code, self._payload, self.text, self.headers = status, payload, text, headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, params, headers))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(responses, **kw):
    return uw.USGSClient(session=FakeSession(responses), use_cache=False, sleep=lambda s: None, **kw)


def test_station_lookup_by_bbox_follows_next_link():
    p1, p2 = load("monitoring_locations_page1.json"), load("monitoring_locations_page2.json")
    p2["links"] = [l for l in p2["links"] if l["rel"] != "next"]
    c = client([Resp(payload=p1), Resp(payload=p2)])
    stations, meta = c.stations(bbox=(-74.6, 40.3, -74.0, 40.8), max_items=10)
    assert len(stations) == 4 and meta["pages"] == 2 and not meta["truncated"]
    first_url, first_params, _ = c.session.calls[0]
    assert first_url.endswith("/collections/monitoring-locations/items")
    assert first_params["bbox"] == "-74.6,40.3,-74,40.8"
    next_href = next(l["href"] for l in p1["links"] if l["rel"] == "next")
    assert c.session.calls[1][0] == next_href and c.session.calls[1][1] is None
    s = stations[0]
    assert s["monitoring_location_id"].startswith("USGS-") and s["latitude"] and s["longitude"]
    assert s["source_url"].startswith("https://waterdata.usgs.gov/monitoring-location/")


def test_max_items_truncates_and_reports():
    c = client([Resp(payload=load("monitoring_locations_page1.json"))])
    stations, meta = c.stations(bbox=(-74.6, 40.3, -74.0, 40.8), max_items=2)
    assert len(stations) == 2 and meta["truncated"] is True and len(c.session.calls) == 1


def test_station_parameters_metadata():
    c = client([Resp(payload=load("time_series_metadata.json"))])
    ts, _ = c.station_parameters("USGS-01407500")
    codes = {t["parameter_code"] for t in ts}
    assert "00060" in codes
    assert all(t["monitoring_location_id"] == "USGS-01407500" for t in ts)
    assert all("begin" in t and "unit_of_measure" in t for t in ts)


def test_continuous_parsing_utc_and_units():
    c = client([Resp(payload=load("continuous.json"))])
    obs, meta = c.continuous("USGS-01407500", "00060", time="PT6H")
    assert obs and all(o["time_kind"] == "instant" for o in obs)
    assert all(o["time"].endswith("+00:00") for o in obs)
    assert {o["unit_of_measure"] for o in obs} == {"ft^3/s"}
    assert all(isinstance(o["value"], float) for o in obs if o["value"] is not None)
    assert c.session.calls[0][1]["time"] == "PT6H" and c.session.calls[0][1]["parameter_code"] == "00060"


def test_daily_parsing_keeps_local_dates():
    c = client([Resp(payload=load("daily.json"))])
    obs, _ = c.daily("USGS-01407500", "00060", start="2026-10-01", end="2026-10-07")
    assert obs and all(o["time_kind"] == "daily" and o["time"] is None for o in obs)
    assert {o["date"] for o in obs} <= {f"2026-10-0{d}" for d in range(1, 8)}
    assert {o["statistic_id"] for o in obs} == {"00003"}
    assert c.session.calls[0][1]["time"] == "2026-10-01/2026-10-07"


def test_normalize_daily_does_not_shift_date():
    f = {"id": "x", "properties": {"time": "2026-10-03", "value": "5.0", "parameter_code": "00060",
                                   "statistic_id": "00003", "unit_of_measure": "ft^3/s"}}
    o = uw.normalize_observation(f, "daily")
    assert o["date"] == "2026-10-03" and o["time"] is None


def test_normalize_continuous_converts_offset_to_utc():
    f = {"id": "y", "properties": {"time": "2026-11-19T07:15:00-05:00", "value": "31.4"}}
    assert uw.normalize_observation(f, "continuous")["time"] == "2026-11-19T12:15:00+00:00"


def test_dedupe_keeps_newest_revision():
    base = {"time_series_id": "ts", "time": "2026-11-19T12:00:00+00:00", "date": "2026-11-19"}
    recs = [dict(base, observation_id=None, value=1.0, last_modified="2026-11-19T12:05:00Z"),
            dict(base, observation_id=None, value=2.0, last_modified="2026-11-19T13:00:00Z"),
            dict(base, observation_id="other", value=3.0, last_modified=None)]
    out = uw.dedupe_observations(recs)
    assert len(out) == 2 and {r["value"] for r in out} == {2.0, 3.0}


def test_latest_continuous_fixture():
    c = client([Resp(payload=load("latest_continuous.json"))])
    obs, _ = c.latest_continuous(ids=["USGS-01407500"], parameter_codes=("00060", "00065"))
    assert obs and {o["parameter_code"] for o in obs} <= {"00060", "00065"}


def test_undocumented_parameter_rejected():
    with pytest.raises(ValueError):
        uw.validate_params("daily", {"sites": "01407500"})     # v0 name, not v1


def test_bad_bbox_rejected():
    with pytest.raises(ValueError):
        uw.bbox_param((10, 50, 5, 40))


def test_http_400_is_not_retried():
    body = (FIX / "error_invalid_query.json").read_text()
    c = client([Resp(status=400, text=body)])
    with pytest.raises(http_utils.SourceError) as e:
        c.daily("USGS-01407500")
    assert e.value.kind == "http_error" and e.value.status == 400 and len(c.session.calls) == 1


def test_rate_limit_then_success_retries():
    c = client([Resp(status=429, text="slow down", headers={"Retry-After": "1"}),
                Resp(payload=load("latest_continuous.json"))])
    obs, _ = c.latest_continuous(ids=["USGS-01407500"])
    assert obs and len(c.session.calls) == 2


def test_network_errors_exhaust_retries():
    s = FakeSession([requests.ConnectionError("down")] * 4)
    with pytest.raises(http_utils.SourceError) as e:
        http_utils.get_json("http://x", session=s, retries=3, sleep=lambda _: None)
    assert e.value.kind == "network_error" and len(s.calls) == 4


def test_non_json_body_is_invalid_response():
    with pytest.raises(http_utils.SourceError) as e:
        http_utils.get_json("http://x", session=FakeSession([Resp(payload=None, text="<html>")]), sleep=lambda _: None)
    assert e.value.kind == "invalid_response"


def test_disk_cache_hit_and_expiry(tmp_path):
    cache = http_utils.DiskCache(tmp_path)
    cache.put("u", {"a": 1}, {"ok": True}, now=1000)
    assert cache.get("u", {"a": 1}, ttl_seconds=60, now=1030) == {"ok": True}
    assert cache.get("u", {"a": 1}, ttl_seconds=60, now=2000) is None
    assert cache.get("u", {"a": 2}, ttl_seconds=60, now=1030) is None


def test_client_uses_cache(tmp_path):
    payload = load("latest_continuous.json")
    c = uw.USGSClient(session=FakeSession([Resp(payload=payload)]), cache_dir=tmp_path, sleep=lambda s: None)
    a, m1 = c.latest_continuous(ids=["USGS-01407500"])
    b, m2 = c.latest_continuous(ids=["USGS-01407500"])
    assert a == b or len(a) == len(b)
    assert len(c.session.calls) == 1 and m2["from_cache"] is True and m1["from_cache"] is False


def test_api_key_sent_as_header(monkeypatch):
    c = client([Resp(payload=load("latest_continuous.json"))], api_key="k123")
    c.latest_continuous(ids=["USGS-01407500"])
    assert c.session.calls[0][2].get("X-Api-Key") == "k123"


def test_historical_context_requires_enough_years():
    hist = [{"date": f"{y}-06-15", "value": float(y - 2000)} for y in range(2015, 2019)]
    assert uw.historical_context(10.0, hist, "2026-06-15")["status"] == "insufficient_history"
    hist = [{"date": f"{y}-06-{d:02d}", "value": float(d)} for y in range(2015, 2025) for d in range(10, 20)]
    ctx = uw.historical_context(100.0, hist, "2026-06-15")
    assert ctx["status"] == "ok" and ctx["percentile"] == 100.0 and ctx["years"] == 10


def test_historical_context_wraps_year_end():
    hist = [{"date": f"{y}-01-02", "value": 1.0} for y in range(2015, 2025)]
    ctx = uw.historical_context(2.0, hist, "2026-12-30")
    assert ctx["status"] == "ok" and ctx["n"] == 10


def test_trend():
    obs = [{"time": f"2026-11-19T{h:02d}:00:00+00:00", "value": 10.0 + h} for h in range(5)]
    t = uw.trend(obs)
    assert t["change"] == 4.0 and abs(t["slope_per_hour"] - 1.0) < 1e-9
    assert uw.trend(obs[:2]) is None


def test_long_retry_after_raises_quota_exhausted():
    s = FakeSession([Resp(status=429, text="quota", headers={"Retry-After": "1779"})])
    with pytest.raises(http_utils.QuotaExhausted) as e:
        http_utils.get_json("http://x", session=s, sleep=lambda _: pytest.fail("must not sleep"))
    assert e.value.retry_after == 1779 and e.value.kind == "rate_limited" and len(s.calls) == 1
