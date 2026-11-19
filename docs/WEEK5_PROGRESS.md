# Week 5 progress - unified map, USGS connector, environmental NLP

## Completed

| Milestone | Result | Files |
|---|---|---|
| M1 Audit | Repository inventory, live/cached/historical split, gaps | `docs/DEVELOPMENT_AUDIT.md` |
| M2 Unified map | One Folium map with toggleable layers (claims by 5-way verdict, claim heatmap, FIRMS VIIRS/MODIS, USGS streamflow, gage height, precipitation, GLOBE placeholder), region / place / coordinate + radius search, date / event / verdict / location-confidence filters, clustering, legend, attribution, last-refresh time, click-for-detail panels, GeoJSON + CSV export (no post text). Only data inside the selected box is sent to the browser. | `dashboard/unified.py`, `views/unified.py`, `app.py` |
| M3 USGS connector | OGC API v1 client: stations, parameters, latest/continuous, latest/daily, bbox series search, cursor pagination, retries, cache, normalization, dedupe, provenance, historical percentiles, trends, CLI | `src/usgs_water.py`, `src/http_utils.py`, `docs/USGS_INTEGRATION.md` |
| M4 USGS on the map | Diamond markers sized by log discharge; station panel with metadata, active parameters, instantaneous chart (1/7/30 days, UTC), 365-day daily-mean chart, USGS station link | `dashboard/unified.py` (`station_panel`) |
| M5 Environmental NLP | Editable YAML vocabulary for 7 categories (terms, hashtags incl. run-on hashtags, misspellings, case-sensitive abbreviations), negation / question / rumour / hedge / figurative cues, rising/falling direction, regional aliases (SoCal, NYC, PNW...), event-date extraction (ISO, US numeric, month-day, day-month, relative, weekdays), claim-relevance labels that stop plain mentions from becoming claims; merged with the existing LLM label without overwriting it | `config/environmental_terms.yaml`, `src/env_terms.py`, `src/date_extraction.py`, `src/evaluate_env_terms.py` |

## Decisions

- Kept Folium/streamlit-folium (already used) instead of adding a new map stack.
- `RegularPolygonMarker` loads a dead CDN plugin that broke the map iframe; USGS markers use CSS `DivIcon`s instead.
- Rules are a transparent second opinion next to the LLM label; disagreements are recorded (`rule_llm_agree`).

## Problems encountered

- The real collection is only on the author's laptop (git-ignored) - the rule
  classifier's agreement with the LLM labels on the 3,329 posts has to be
  produced there: `python src/evaluate_env_terms.py`.
- GLOBE Observer has no connector in the repo; the map lists the layer and says so.

## Pending

- GLOBE Observer API connector.
- Air-quality / precipitation / NWS layers (see `docs/SCIENTIFIC_VALIDATION.md`).
