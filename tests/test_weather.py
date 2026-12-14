"""Offline tests for weather_verification (Open-Meteo) and pipeline wiring."""
import json
from datetime import date

import pytest

import claim_pipeline
import weather_verification as wth


def _fake_obs(days):
    return {"days": [{"date": d, "precip_mm": p, "wind_max_kmh": w}
                      for d, p, w in days],
            "grid_lat": 40.7, "grid_lon": -74.0, "elevation_m": 10.0,
            "source_url": wth.ARCHIVE_URL, "retrieved_at": "2026-01-01T00:00:00+00:00"}


def _claim(**kw):
    base = {"claim_id": "c1", "text": "Huge storm hits the coast tonight",
            "latitude": 40.7, "longitude": -74.0, "event_date": "2026-10-15",
            "uncertainty_days": 1}
    base.update(kw)
    return base


def test_fetch_daily_obs_parses_response(monkeypatch):
    payload = {"latitude": 40.7, "longitude": -74.0, "elevation": 10.0,
               "daily": {"time": ["2026-10-14", "2026-10-15", "2026-10-16"],
                         "precipitation_sum": [1.0, 30.0, 2.0],
                         "wind_speed_10m_max": [20.0, 90.0, 25.0]}}
    monkeypatch.setattr(wth.http_utils, "get_json", lambda *a, **k: payload)
    obs = wth.fetch_daily_obs(40.7, -74.0, "2026-10-15", 1)
    assert len(obs["days"]) == 3
    assert obs["days"][1]["precip_mm"] == 30.0


def test_heavy_rain_claim_supported(monkeypatch):
    monkeypatch.setattr(wth, "fetch_daily_obs",
                        lambda *a, **k: _fake_obs([("2026-10-14", 1, 10), ("2026-10-15", 60, 15)]))
    rec = wth.verify_weather_claim(_claim(text="It rained so hard all night, roads flooded"))
    assert rec["verdict"] == "Supported"
    assert "60.0 mm" in rec["explanation"]


def test_calm_day_is_inconclusive_not_contradicted(monkeypatch):
    monkeypatch.setattr(wth, "fetch_daily_obs",
                        lambda *a, **k: _fake_obs([("2026-10-15", 0.5, 12)]))
    rec = wth.verify_weather_claim(_claim(text="tornado touched down near the school"))
    assert rec["verdict"] == "Insufficient evidence"  # tornado not observable here
    rec2 = wth.verify_weather_claim(_claim(text="heavy rainstorm flooded the highway"))
    assert rec2["verdict"] == "Inconclusive"


def test_missing_coords_insufficient():
    rec = wth.verify_weather_claim(_claim(latitude=None))
    assert rec["verdict"] == "Insufficient evidence"


def test_api_failure_insufficient(monkeypatch):
    def boom(*a, **k):
        raise wth.http_utils.SourceError("network_error", "down")
    monkeypatch.setattr(wth.http_utils, "get_json", boom)
    rec = wth.verify_weather_claim(_claim())
    assert rec["verdict"] == "Insufficient evidence"


def test_precip_context_never_raises(monkeypatch):
    monkeypatch.setattr(wth, "fetch_daily_obs",
                        lambda *a, **k: _fake_obs([("2026-10-15", 12.5, 10)]))
    pc = wth.precip_context(1.0, 2.0, "2026-10-15")
    assert pc["max_daily_mm"] == 12.5


def test_language_detection():
    assert claim_pipeline.detect_language("The river is flooding Main Street") == "en"
    assert claim_pipeline.detect_language("Il fiume ha esondato a Roma ieri") in ("it", "es", "fr", "pt")
    assert claim_pipeline.detect_language("") is None
    assert claim_pipeline.detect_language(None) is None


def test_pipeline_routes_severe_weather(monkeypatch):
    monkeypatch.setattr(wth, "fetch_daily_obs",
                        lambda *a, **k: _fake_obs([("2026-10-15", 55.0, 20)]))
    post = {"post_id": "p1", "text": "Massive rainstorm overnight, everything is underwater",
            "created_at": "2026-10-15T12:00:00Z", "latitude": 40.7, "longitude": -74.0,
            "llm_hazard_type": "severe_weather", "llm_is_hazard_claim": "true"}
    rec = claim_pipeline.verify_post(post, geocode_fn=lambda *a, **k: None)
    assert rec["category"] == "severe_weather"
    assert rec["verdict"] == "Supported"
    assert "Open-Meteo" in rec["scientific_sources"]


def test_pipeline_water_fallback_uses_precip(monkeypatch):
    """Outside USGS coverage -> Open-Meteo precip context upgrades Insufficient -> Inconclusive."""
    monkeypatch.setattr(claim_pipeline.wv, "verify_water_claim",
                        lambda *a, **k: {"verdict": "Insufficient evidence",
                                         "explanation": "outside USGS coverage",
                                         "source_status": "outside_coverage",
                                         "scientific_sources": "USGS Water Data OGC API v1",
                                         "limitations": [], "measurements": []})
    monkeypatch.setattr(claim_pipeline.wth, "precip_context",
                        lambda *a, **k: {"max_daily_mm": 40.0, "date": "2026-10-10",
                                         "source_url": "x", "retrieved_at": "y", "days": []})
    post = {"post_id": "p2", "text": "Flash flooding in Istanbul after the storm",
            "created_at": "2026-10-10T12:00:00Z", "latitude": 41.0, "longitude": 29.0,
            "llm_hazard_type": "flood", "llm_is_hazard_claim": "true",
            "llm_location": "Istanbul"}
    rec = claim_pipeline.verify_post(post, geocode_fn=lambda *a, **k: {
        "latitude": 41.0, "longitude": 29.0, "location_confidence": 0.9,
        "ambiguity_status": "resolved", "display_name": "Istanbul"})
    assert rec["verdict"] == "Inconclusive"
    assert "precipitation_context" in rec["evidence"]
    assert "Open-Meteo" in rec["scientific_sources"]
