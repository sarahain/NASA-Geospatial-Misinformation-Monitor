"""Weather / severe-weather verification via Open-Meteo archive (ERA5 reanalysis).

Free, no API key, worldwide, historical back to ~1940. Complements USGS gauges
(US-only) and gives non-US flood claims at least precipitation context, and
gives severe-weather claims (tornado / hurricane / hail / storm) observed
wind + precipitation on the event date.

Honesty rules:
    * Point/grid reanalysis cannot confirm a tornado, hail shaft, or lightning
      strike -> those subtypes return "Insufficient evidence" unless an
      extreme wind/precip observation is itself the claim.
    * Heavy rain is consistent with flooding but does not prove water reached
      the claimed place -> precipitation context never upgrades a flood claim
      to "Supported" on its own.
    * Missing archive coverage or API failure -> "Insufficient evidence".
    * Absence of extreme weather is NOT "Contradicted".

Verdicts: Supported | Inconclusive | Insufficient evidence.
"""
import logging
import re
from datetime import date, datetime, timedelta, timezone

import http_utils

log = logging.getLogger("weather_verification")
VERSION = "weather_verification-1.0"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
USER_AGENT = {"User-Agent": "NASA-Geospatial-Misinformation-Monitor/1.0 (research)"}

# thresholds on daily aggregates (documented in docs/WEEK8 notes / handoff)
HEAVY_RAIN_MM = 25.0          # ~1 inch in a day
EXTREME_RAIN_MM = 50.0        # ~2 inches in a day
GALE_STORM_KMH = 75.0         # ~41 kt, hurricane-force threshold is ~118 km/h;
                              # 10 m wind reanalysis under-reads gusts, so use 75
STORM_FORCE_KMH = 100.0

# claim subtype keywords -> what Open-Meteo can actually speak to
WIND_TYPES = ("hurricane", "typhoon", "cyclone", "tropical storm", "wind storm",
              "windstorm", " derechos")
RAIN_TYPES = ("rain", "rained", "rainfall", "downpour", "monsoon", "thunderstorm",
              "storm", "precipitation")
UNVERIFIABLE_SUBTYPES = ("tornado", "hail", "lightning", "funnel cloud", "waterspout")


def _parse_day(event_date):
    if isinstance(event_date, datetime):
        return event_date.date()
    if isinstance(event_date, date):
        return event_date
    try:
        return datetime.fromisoformat(str(event_date)[:10]).date()
    except (ValueError, TypeError):
        return None


def _claim_subtype(text):
    t = (text or "").lower()
    if any(k in t for k in UNVERIFIABLE_SUBTYPES):
        return "unverifiable_subtype"
    if any(k in t for k in WIND_TYPES):
        return "wind"
    if any(k in t for k in RAIN_TYPES):
        return "rain"
    return "general"


def fetch_daily_obs(latitude, longitude, event_date, uncertainty_days=None, session=None):
    """Return Open-Meteo daily aggregates around ``event_date``.

    Returns dict with ``days``: [{date, precip_mm, wind_max_kmh}], plus
    ``source_url`` and ``retrieved_at``. Raises http_utils.SourceError on failure.
    """
    d0 = _parse_day(event_date)
    if d0 is None:
        return None
    pad = max(0, int(uncertainty_days or 0))
    start = d0 - timedelta(days=pad)
    end = d0 + timedelta(days=pad)
    params = {
        "latitude": latitude, "longitude": longitude,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": "precipitation_sum,wind_speed_10m_max",
        "timezone": "UTC",
    }
    data = http_utils.get_json(ARCHIVE_URL, params=params, headers=USER_AGENT,
                               session=session, timeout=60)
    daily = data.get("daily") or {}
    times, precip, wind = daily.get("time") or [], daily.get("precipitation_sum") or [], \
        daily.get("wind_speed_10m_max") or []
    days = [{"date": t, "precip_mm": p, "wind_max_kmh": w}
            for t, p, w in zip(times, precip, wind)]
    return {"days": days, "grid_lat": data.get("latitude"), "grid_lon": data.get("longitude"),
            "elevation_m": data.get("elevation"),
            "source_url": ARCHIVE_URL, "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def _extreme_summary(days):
    """Summarize the window: max precip day, max wind day."""
    best_rain = max(days, key=lambda d: d["precip_mm"] or 0) if days else None
    best_wind = max(days, key=lambda d: d["wind_max_kmh"] or 0) if days else None
    return best_rain, best_wind


def verify_weather_claim(claim, session=None):
    """Verify a severe-weather claim against Open-Meteo daily observations.

    ``claim``: dict with claim_id, text, latitude, longitude, event_date,
    uncertainty_days. Never returns "Contradicted".
    """
    rec = {
        "claim_id": claim.get("claim_id"), "model_version": VERSION,
        "scientific_sources": "Open-Meteo Historical Weather API (ERA5 reanalysis)",
        "verdict": "Insufficient evidence", "explanation": "",
        "measurements": [], "limitations": [], "uncertainty": "high",
        "evidence": {},
    }
    lat, lon = claim.get("latitude"), claim.get("longitude")
    if lat in (None, "") or lon in (None, ""):
        rec["explanation"] = "No resolved location; weather observations need coordinates."
        return rec
    d0 = _parse_day(claim.get("event_date"))
    if d0 is None:
        rec["explanation"] = "No resolved event date; weather observations need a date."
        return rec

    try:
        obs = fetch_daily_obs(float(lat), float(lon), d0,
                              claim.get("uncertainty_days"), session=session)
    except Exception as exc:  # noqa: BLE001 - any failure -> insufficient, never crash batch
        log.warning("open-meteo fetch failed: %r", exc)
        rec["explanation"] = f"Weather archive could not be queried ({exc.__class__.__name__})."
        rec["limitations"].append("Open-Meteo archive unavailable for this request.")
        return rec
    if not obs or not obs["days"]:
        rec["explanation"] = "Weather archive returned no daily values for the event window."
        return rec

    days = obs["days"]
    best_rain, best_wind = _extreme_summary(days)
    text = claim.get("text") or ""
    subtype = _claim_subtype(text)

    rec["measurements"] = [
        {"type": "precipitation_sum_mm", "date": best_rain["date"], "value": best_rain["precip_mm"],
         "note": "daily total, ERA5 reanalysis grid"},
        {"type": "wind_speed_10m_max_kmh", "date": best_wind["date"], "value": best_wind["wind_max_kmh"],
         "note": "daily max 10 m wind, ERA5 reanalysis grid"},
    ]
    rec["evidence"] = {
        "source": "Open-Meteo archive-api (ERA5)", "source_url": obs["source_url"],
        "retrieved_at": obs["retrieved_at"], "grid_lat": obs["grid_lat"], "grid_lon": obs["grid_lon"],
        "elevation_m": obs["elevation_m"], "window_days": len(days),
        "series": days,
    }
    rec["limitations"].append(
        "ERA5 reanalysis is model/grid data (~25 km), not a station or storm report; "
        "it cannot confirm tornadoes, hail, lightning, or localized damage.")
    rec["limitations"].append(
        "Publication time of reanalysis fields is retrospective; treat as retrospective evidence.")

    max_rain = best_rain["precip_mm"] or 0.0
    max_wind = best_wind["wind_max_kmh"] or 0.0
    rain_mm_txt = f"{max_rain:.1f} mm"
    wind_txt = f"{max_wind:.0f} km/h"

    if subtype == "unverifiable_subtype":
        rec["verdict"] = "Insufficient evidence"
        rec["explanation"] = (
            f"Claim appears to assert {subtype.replace('_', ' ')}; Open-Meteo reanalysis "
            f"cannot confirm it (max rain {rain_mm_txt}, max wind {wind_txt} in window). "
            "Storm reports or damage imagery would be needed.")
        return rec

    supported = False
    reasons = []
    if subtype in ("wind", "general") and max_wind >= GALE_STORM_KMH:
        supported = True
        reasons.append(f"max 10 m wind {wind_txt} on {best_wind['date']} exceeds gale threshold")
    if subtype in ("rain", "general") and max_rain >= HEAVY_RAIN_MM:
        supported = True
        reasons.append(f"daily precipitation {rain_mm_txt} on {best_rain['date']} exceeds heavy-rain threshold")

    if supported:
        rec["verdict"] = "Supported"
        rec["uncertainty"] = "moderate"
        rec["explanation"] = ("Observed " + "; ".join(reasons) +
                              ". Grid-scale reanalysis is consistent with the claimed severe weather; "
                              "it does not confirm damage or exact timing.")
        return rec

    rec["verdict"] = "Inconclusive"
    rec["explanation"] = (
        f"No extreme observed in window (max rain {rain_mm_txt}, max wind {wind_txt}); "
        "this neither confirms nor rules out the claim - localized storms and reanalysis "
        "smoothing can hide them.")
    return rec


def precip_context(latitude, longitude, event_date, uncertainty_days=None, session=None):
    """Lightweight precipitation summary for supplementary flood context.

    Returns dict {max_daily_mm, date, source_url} or None. Never raises.
    """
    try:
        obs = fetch_daily_obs(latitude, longitude, event_date, uncertainty_days, session=session)
    except Exception:  # noqa: BLE001
        return None
    if not obs or not obs["days"]:
        return None
    best = max(obs["days"], key=lambda d: d["precip_mm"] or 0)
    return {"max_daily_mm": best["precip_mm"], "date": best["date"],
            "source_url": obs["source_url"], "retrieved_at": obs["retrieved_at"],
            "days": obs["days"]}
