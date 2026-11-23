# Week 6 progress - verification, live ingestion, database, HPC

## Completed

| Milestone | Result | Files |
|---|---|---|
| M6 Claim <-> NASA/USGS evidence | End-to-end pipeline with category-appropriate sources, 5 verdicts, limitations, uncertainty, model version, processing time, manual-review fields; resumable and shardable | `src/claim_pipeline.py`, `src/water_verification.py`, `docs/SCIENTIFIC_VALIDATION.md` |
| M7 Live ingestion + dashboard | Incremental USGS continuous / daily / station jobs and regional FIRMS job with retry/backoff and dedupe; `ingestion_status.json` separates last success from newest observation; pages **USGS water monitoring**, **Scientific verification** (counts, charts, filters, manual review form) and **System & API health** (real counts, job freshness, credentials set/unset, USGS probe) | `src/ingest_jobs.py`, `dashboard/unified.py`, `views/{usgs,science,health}.py` |
| M7 Database | Migration 002 (posts, categories, claims, NASA/USGS observations, time series, verification results, evidence links, ingestion jobs, manual reviews; GiST indexes; CHECK constraints), loader with idempotent upserts; tested against PostGIS 16-3.4 | `database/migrations/002_weeks5_6_monitoring.sql`, `src/db_store.py`, `docs/DATA_PIPELINE.md` |
| M8 HPC / VM | CPU/GPU requirement split, setup / batch / dashboard scripts, cron example, 3 Slurm scripts, Apptainer definition, Dockerfile + Compose + `.dockerignore`, health check, `NLP_DEVICE` switch, `.env.example`, list of unknown Kean details | `deploy/`, `requirements-core.txt`, `requirements-gpu.txt`, `src/healthcheck.py`, `docs/HPC_DEPLOYMENT.md` |
| M9 Tests + docs | 237 tests (95 new; 3 need PostGIS); this document set; README section | `docs/TEST_RESULTS.md`, `README.md` |
| Optional TikTok | Research API adapter mapped to the post schema, hard-disabled until access is approved | `src/tiktok_research.py` |

## Results

- Live demonstration on synthetic posts (real USGS data): 1 Supported, 2
  Inconclusive, 1 Contradicted for water claims; question / forecast / hurricane /
  air-quality posts correctly "Not verifiable"; wildfire without a key
  "Insufficient evidence". See the table in `docs/SCIENTIFIC_VALIDATION.md`.
- **Real collection (2026-11-23):** all 3,102 LLM-flagged hazard posts of the
  3,329-post collection were processed (resumable run; quota pauses never
  written as results). Verdicts are automated and unreviewed
  (`review_status = pending` for all):

  | Category (rule + LLM) | Posts | Supported | Inconclusive | Insufficient evidence | Not verifiable |
  |---|---|---|---|---|---|
  | wildfire (NASA FIRMS) | 801 | 410 | 282 | 29 | 80 |
  | flood / hydrology (USGS) | 563 | 27 | 145 | 280 | 111 |
  | severe weather | 1,454 | - | - | - | 1,454 |
  | land change / air quality / none | 284 | - | - | - | 284 |
  | **Total** | **3,102** | **437** | **427** | **309** | **1,929** |

  - No claim was *Contradicted*: absence of a FIRMS detection or a gauge
    reading is reported as Inconclusive / Insufficient, never as disproof.
  - Insufficient evidence (309): 140 water claims outside USGS coverage, 93 with
    no discharge/gage-height station within 25 km, 64 with no resolvable
    location/date, 12 where nearby gauges had no data for the window.
  - Not verifiable (1,929): mostly severe weather (no NWS connector yet), plus
    posts the rules classed as non-claims (no environmental term, questions,
    forecasts, denials, figurative use).
  - Rule category agrees with the LLM category on 2,253 / 3,102 posts (72.6%);
    on all 2,615 LLM-labelled hazard posts the agreement is 89.5%
    (`data/evaluation/env_terms_summary.json`).
- No accuracy, precision or recall is reported: there are no human labels for
  water claims, and LLM labels are not ground truth.

## Not done / blockers

- The real-collection verdicts have not been manually reviewed.
- FIRMS live ingestion was exercised only through tests (no `FIRMS_MAP_KEY` in
  this environment).
- NOAA/NWS, AirNow, Drought Monitor and GLOBE connectors are not implemented.
- No deployment on Kean infrastructure (by design; details unknown).

## Next steps

1. Hand-label ~100 wildfire and ~100 water/flood claims from the real run
   (Scientific verification page) for a first precision/recall estimate.
2. NWS alerts / precipitation (api.weather.gov) for severe-weather and pluvial flooding.
3. HUC / NHDPlus flowline matching instead of waterbody-name matching.
4. Confirm the Kean infrastructure questions in `docs/HPC_DEPLOYMENT.md`.
