# Scientific validation rules

Pipeline (`src/claim_pipeline.py`):

`post -> environmental classification (env_terms + existing LLM label) -> claim relevance -> location (LLM location / regional alias -> Week 3 resolver) -> event date (date_extraction) -> source selection -> spatial/temporal matching -> assessment -> record`

## Verdicts

| Verdict | Meaning |
|---|---|
| Supported | Observations from an appropriate source, at the right place/time, show the asserted condition. |
| Contradicted | A hydrologically relevant source with data in the window **and** station history shows the opposite condition. |
| Inconclusive | Data exist but do not clearly support or contradict, or the evidence is indirect (e.g. a gauge on another stream; FIRMS returned data but no pixel matched). |
| Insufficient evidence | No station/coverage, no data in the window, unresolved location/date, missing key, API failure. |
| Not verifiable using integrated sources | Not an asserted claim (negation, question, rumour, forecast, figurative), or a category with no integrated source yet. |

Missing data never produces *Contradicted*.

## Source selection

| Category | Source | Status |
|---|---|---|
| wildfire | NASA FIRMS VIIRS + MODIS (existing `satellite_verification.py`, 25 km / 48 h) | implemented |
| flood, hydrology (river rising/falling) | USGS continuous (<=120 days old) else daily; discharge preferred, gage height fallback | implemented |
| drought (low flow) | USGS discharge vs station seasonal history | implemented (not an official drought classification) |
| severe weather / precipitation | NOAA/NWS (`api.weather.gov`) | not integrated -> "Not verifiable" |
| air quality / smoke | EPA AirNow, NASA TEMPO | not integrated |
| land change, landslides | GLOBE Land Cover, Landsat | not integrated |

## Water rules (`src/water_verification.py`)

0. Points outside US states/territories (`usgs_water.in_usgs_coverage`) are not
   queried: "Insufficient evidence" with `source_status=outside_coverage`.
1. Candidate gauges = USGS time series for 00060/00065 inside a 25 km box whose
   `begin`/`end` coverage includes the event date (peak-only series ignored).
2. Gauges on the waterbody named in the post (`"Raritan River"` vs station
   `"Raritan River below Calco Dam..."`) are preferred and marked
   `named_waterbody_match`; otherwise `proximity_only`. Proximity-only evidence is
   **capped at Inconclusive** - a nearby gauge may be on another stream/watershed.
3. Window: event date -2 d ... +1 d, widened by the date-extraction uncertainty.
4. Rise = peak >= +20 % over the window start; fall = trough <= -20 %.
5. Magnitude is ranked against the station's own daily means for the same
   +/-7-day seasonal window in >= 5 other years (percentile). High >= 90th, low <= 10th.
6. High-water claims: Supported if rise or >= 90th percentile; Contradicted only if
   steady/falling **and** at normal/low percentile (needs history); else Inconclusive.
7. Low-flow claims: Supported if <= 10th percentile (or clear fall without history);
   Contradicted if >= 50th percentile; else Inconclusive.

Limitations attached to every record: gauges are not a weather/flood-extent
dataset; a rise does not prove flooding or damage; low flow is not a drought
declaration; provisional values; distance-only station selection.

## Record fields

`claim_id, original_claim, platform, published_at, category, rule_categories,
llm_category, rule_llm_agree, claim_relevance, event_date, date_expression,
date_method, date_uncertainty_days, location_text, latitude, longitude,
location_confidence, scientific_sources, observation_ids, distance_km,
temporal_difference_hours, measurements, limitations, uncertainty, verdict,
explanation, evidence{station_id, station_url, hydrologic_relevance, parameter,
unit, series_kind, trend, historical_context, approval_status, source_url,
retrieved_at}, model_version, processed_at, review_status, reviewer_verdict`.

Manual reviews go to `data/processed/manual_reviews.csv` (dashboard form) or the
`manual_reviews` table; automated verdicts and original LLM labels are never edited.

## Worked examples (live USGS data, 2026-11-19, synthetic post text)

| Synthetic post | Gauge | Verdict | Why |
|---|---|---|---|
| "Delaware River flooding downtown Trenton" (11-18) | Delaware River at Trenton NJ, 1.5 km | Supported | discharge rose +162 % in window, peak 13,200 ft^3/s |
| "Raritan River is rising fast" (11-17) | Raritan River below Calco Dam, 1.8 km | Inconclusive | window began near a peak (net fall), 81st percentile |
| "Assunpink Creek is nearly dry - drought" (10-01) | Assunpink Creek at Trenton NJ, 1.0 km | Contradicted | flow at the 81st seasonal percentile |
| "Passaic River overflowed its banks yesterday" (11-17) | Passaic River abv Beatties Dam, 0.6 km | Inconclusive | gage height only (no history ranking), -4 % change |

These are demonstrations of the rules, not an accuracy evaluation.

## Not done / known limitations

- No human-labelled ground truth for the water claims -> no accuracy reported.
- Watershed relevance uses waterbody names, not HUC/flowline topology (NHDPlus).
- Gage height is not ranked against history (daily gage-height stats are sparse).
- Urban/pluvial flooding and coastal surge are not observable by stream gauges.
