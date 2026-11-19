import csv
import json

import pytest

import healthcheck
import ingest_jobs as ij
import tiktok_research as tt
import usgs_water as uw


class FakeUSGS:
    def __init__(self, obs, fail=None):
        self.obs, self.fail = obs, fail

    def latest_continuous(self, bbox=None, parameter_codes=None):
        if self.fail:
            raise uw.SourceError(self.fail, "down")
        return self.obs, {"truncated": False}

    latest_daily = latest_continuous


OBS = [{"observation_id": "a", "monitoring_location_id": "USGS-1", "time": "2026-11-19T12:00:00+00:00", "value": 1.0},
       {"observation_id": "b", "monitoring_location_id": "USGS-2", "time": "2026-11-19T12:15:00+00:00", "value": 2.0}]


def test_usgs_ingestion_is_incremental(tmp_path):
    st = tmp_path / "status.json"
    e1 = ij.usgs_observations("New Jersey", client=FakeUSGS(OBS), live_dir=tmp_path, status_path=st)
    e2 = ij.usgs_observations("New Jersey", client=FakeUSGS(OBS + [dict(OBS[0], observation_id="c")]),
                              live_dir=tmp_path, status_path=st)
    assert (e1["records_new"], e2["records_new"], e2["records_total"]) == (2, 1, 3)
    assert e2["last_observation"] == "2026-11-19T12:15:00+00:00" and e2["stations"] == 2
    with open(tmp_path / "usgs_continuous.csv") as fh:
        assert [r["observation_id"] for r in csv.DictReader(fh)] == ["a", "b", "c"]


def test_failure_keeps_last_success_and_counts(tmp_path):
    st = tmp_path / "status.json"
    ij.usgs_observations("New Jersey", client=FakeUSGS(OBS), live_dir=tmp_path, status_path=st)
    ok = json.loads(st.read_text())["usgs-continuous:New Jersey"]["last_success"]
    ij.usgs_observations("New Jersey", client=FakeUSGS([], fail="network_error"), live_dir=tmp_path, status_path=st)
    e = ij.usgs_observations("New Jersey", client=FakeUSGS([], fail="rate_limited"), live_dir=tmp_path, status_path=st)
    assert e["status"] == "rate_limited" and e["consecutive_failures"] == 2 and e["last_success"] == ok
    assert e["last_observation"] == "2026-11-19T12:15:00+00:00"     # data timestamp preserved, not overwritten


def test_daily_and_continuous_are_separate_jobs(tmp_path):
    st = tmp_path / "status.json"
    ij.usgs_observations("New Jersey", client=FakeUSGS(OBS), live_dir=tmp_path, status_path=st)
    ij.usgs_observations("New Jersey", daily=True, client=FakeUSGS(OBS), live_dir=tmp_path, status_path=st)
    assert set(json.loads(st.read_text())) == {"usgs-continuous:New Jersey", "usgs-daily:New Jersey"}
    assert (tmp_path / "usgs_daily.csv").exists() and (tmp_path / "usgs_continuous.csv").exists()


def _det(lat, t="0930"):
    return {"latitude": lat, "longitude": "-120.0", "acq_date": "2026-11-19", "acq_time": t, "satellite": "N20",
            "instrument": "VIIRS", "frp": "3"}


def test_firms_retry_then_dedupe(tmp_path):
    calls = []

    def fetch(bbox, date, source=None, day_range=1):
        calls.append(source)
        if len(calls) == 1:
            return None, "api_error", "HTTP 503"
        return [_det("34.1"), _det("34.1"), _det("34.2")], "ok", ""

    st = tmp_path / "s.json"
    e = ij.firms_region("California", products=("VIIRS_NOAA20_NRT",), fetch=fetch, sleep=lambda s: None,
                        live_dir=tmp_path, status_path=st, date="2026-11-19")
    assert e["status"] == "ok" and e["records_new"] == 2 and len(calls) == 2
    e = ij.firms_region("California", products=("VIIRS_NOAA20_NRT",), fetch=fetch, sleep=lambda s: None,
                        live_dir=tmp_path, status_path=st, date="2026-11-19")
    assert e["records_new"] == 0 and e["records_total"] == 2
    assert e["last_observation"] == "2026-11-19T09:30:00+00:00"


def test_firms_without_key(tmp_path):
    e = ij.firms_region("California", fetch=lambda *a, **k: (None, "no_key", ""), live_dir=tmp_path,
                        status_path=tmp_path / "s.json")
    assert e["status"] == "no_key" and not (tmp_path / "firms_detections.csv").exists()


def test_firms_all_products_fail(tmp_path):
    e = ij.firms_region("California", products=("A", "B"), fetch=lambda *a, **k: (None, "api_error", "x"),
                        retries=1, sleep=lambda s: None, live_dir=tmp_path, status_path=tmp_path / "s.json")
    assert e["status"] == "api_error" and "A:" in e["error"] and "B:" in e["error"]


def test_tiktok_adapter_inactive():
    assert tt.ENABLED is False and tt.status().startswith("disabled")
    with pytest.raises(tt.NotApproved):
        tt.search(["wildfire"], "20260101", "20260107")
    p = tt.to_post({"id": 7, "video_description": "fire", "create_time": 1767225600, "hashtag_names": ["fire"]})
    assert p["post_id"] == "tiktok-7" and p["platform"] == "TikTok" and p["created_at"].startswith("2026-01-01")


def test_healthcheck_offline_never_reveals_secrets(monkeypatch):
    monkeypatch.setenv("FIRMS_MAP_KEY", "supersecretvalue")
    r = healthcheck.check(offline=True)
    assert r["secrets_set"]["FIRMS_MAP_KEY"] is True
    assert "supersecretvalue" not in json.dumps(r)
    assert r["required"]["pandas"]["ok"] and "network" not in r
