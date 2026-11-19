# Test results (2026-11-19)

Environment: Ubuntu 22.04 VM, Python 3.10.12, 2 CPUs, no GPU, spaCy
`en_core_web_sm`, PostGIS `postgis/postgis:16-3.4` in Docker.

```bash
.venv/bin/python -m pytest -q
# with the PostGIS tests:
docker run -d --name misinfo-postgis -e POSTGRES_PASSWORD=devpass -e POSTGRES_DB=misinfo_monitor -p 55432:5432 postgis/postgis:16-3.4
TEST_DATABASE_URL=postgresql://postgres:devpass@localhost:55432/misinfo_monitor .venv/bin/python -m pytest -q
```

| Suite | Tests | Result |
|---|---|---|
| Baseline before changes | 142 | 142 passed |
| `tests/test_usgs_water.py` - stations, pagination, truncation, parameters, continuous/daily parsing, UTC, dates, dedupe, HTTP 400/429/network/non-JSON, cache, API key, percentiles, trend | 21 | passed |
| `tests/test_env_terms_dates.py` - categories, hashtags, misspellings, abbreviations, negation, questions, rumours, forecasts, figurative, aliases, config-driven terms, LLM merge, event dates | 31 | passed |
| `tests/test_water_verification.py` - supported / capped-inconclusive / contradicted / no station / inactive series / no data / API failure / future / missing coords / daily path for old events / drought / waterbody matching / pipeline routing + resume / wildfire without key | 13 | passed |
| `tests/test_ingest_jobs.py` - incremental USGS, failure bookkeeping, separate daily job, FIRMS retry + dedupe, no key, all products failing, TikTok adapter disabled, health check hides secrets | 8 | passed |
| `tests/test_db_store.py` (PostGIS) - idempotent migrations, upsert dedupe, daily vs instant columns, ST_DWithin query, verification history, verdict CHECK | 3 | passed (skipped without `TEST_DATABASE_URL`) |
| `tests/test_dashboard.py` - all 15 pages render, unified-map / verification / health metrics computed from data | 23 (7 new) | passed |
| **Total** | **225** | **225 passed in 17.5 s** |

## Live integration checks (real APIs, not part of the offline suite)

| Check | Result |
|---|---|
| USGS stations, NJ bbox | 4,076 `ST` stations |
| USGS latest-continuous, NJ | 679 values / 266 stations; re-run added 0 duplicates |
| USGS latest-daily, NJ | 401 values |
| `claim_pipeline.py` on `tests/fixtures/synthetic_posts.csv` | 8 records in 1.3 s; verdicts in `docs/SCIENTIFIC_VALIDATION.md` |
| `db_store.py migrate` + `load-live` twice | 4,076 stations, 1,080 observations, no duplicates |
| `healthcheck.py` | OK; USGS 200, Nominatim 200, FIRMS reachable (401 for DEMO key, expected) |
| Streamlit (`streamlit run app.py`) headless browser | Unified map, USGS monitoring and Health pages render with no JS errors |
| `docker build -f deploy/docker/Dockerfile .` | built; `healthcheck.py --offline` OK inside the container. A rebuild after adding `.dockerignore` was blocked by Docker Hub rate limiting (HTTP 429) on the base image |
| FIRMS live ingestion | not run (no `FIRMS_MAP_KEY` here); covered by mocked tests |

## Model evaluation

No precision/recall/F1 or confusion matrix is reported for the new classifier
or verifier: there are no human labels for these tasks yet, and the LLM labels
are not ground truth. `src/evaluate_env_terms.py` produces an *agreement* table
(rule vs LLM) on the real collection and computes classification metrics only if
`data/annotations/manual_labels.csv` exists. The existing Week 3 NER evaluation
is unchanged.
