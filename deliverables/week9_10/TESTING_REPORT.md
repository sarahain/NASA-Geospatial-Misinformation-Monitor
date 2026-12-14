# Testing report

## Automated tests

| Run | Command | Executed | Passed | Failed | Skipped | Time |
|---|---|---|---|---|---|---|
| 2026-12-14 ~01:15 UTC | `.venv/bin/python -m pytest tests/ -q` | 391 | 388 | 0 | 3 | 45.1 s |
| 2026-12-14 ~13:47 UTC (inside `run.py validate-all`) | same | 391 | 388 | 0 | 3 | 51.9 s |

Skipped: 3 tests in `tests/test_db_store.py` — `TEST_DATABASE_URL` is not set (no PostgreSQL test database on this machine).

New in Weeks 9–10: `tests/test_week9_10.py`, 22 tests covering the six outcomes, threshold re-labelling, what-if moves and coverage limits, FIRMS control helpers, event-classification split, and the dataset audit. All offline.

At the start of Weeks 9–10 the suite had one failing test (`test_fusion_page_shows_counts_from_the_output_file`) and hung on the Streamlit page tests; both were fixed.

| 2026-12-14 ~14:10 UTC (after adding the verification map) | same | 394 | 391 | 0 | 3 | 50.2 s |

## Verification map (landing page)

`dashboard/mapview.py`, served at `/`. Checked in headless Chrome: landing view (2,816 located claims drawn), a selected claim (zoom, radius ring, observations, evidence panel), satellite basemap, and radius 25 → 5 km changing the outcome from Supported to Insufficient evidence; 0 exceptions. Clicking a dot directly on the map canvas was not automated; selection was driven through the `?claim=<id>` link and session state.

The map also carries, as switchable layers: FIRMS archive detections for the claims, live FIRMS detections (key), USGS gauges used as evidence, live USGS gauge readings (key), and NASA GIBS daily imagery and overlays (no key). Checked in headless Chrome with 0 exceptions: live fires over the United States (2,119 detections at the time), and a selected claim with the VIIRS image of its event date plus live gauges (108 stations). Not checked in a browser: the GIBS overlays (flood, rainfall, aerosol, GOES, TEMPO), claim density, and live fires at world scale.

## Full validation command

`python run.py validate-all` ran healthcheck, demo pipeline, dataset audit, experiments and tests: **ALL STEPS PASSED**, exit 0 (log: `logs/validate_all.log`, not committed).

## Dashboard

Application-level: Streamlit `AppTest` tests in `tests/test_dashboard.py`, `test_live_pages.py`, `test_research_pages.py` (part of the suite above).

Browser: headless Chrome via Selenium against `http://localhost:8501` on 2026-12-14 (`results/week9_10/screenshots/browser_checks.json`). `/healthz` returned 200.

| Page | Loaded | Exceptions | Charts | Download buttons |
|---|---|---|---|---|
| Research overview | yes | 0 | 2 | 0 |
| Claim investigation | yes (map rendered) | 0 | 0 | 1 |
| Experimental results | yes | 0 | 3 | 0 |
| Limitations and exports | yes | 0 | 0 | 4 |
| Evidence map | yes | 0 | 0 | 0 |
| Evidence fusion | yes | 0 | 2 | 2 |
| Evaluation and data quality | yes | 0 | 3 | 1 |
| HPC benchmarks | yes | 0 | 2 | 0 |

No credential strings appeared in page text.

Not verified in a browser: the other 17 pages (older Week 2–7 views; several are covered by AppTest), clicking download buttons, filter interactions, and the what-if controls (these were exercised through AppTest only). Only the Claim investigation screenshot was inspected by eye. Screenshots are kept locally and not committed because some show post text.

## Other checks

- `python src/privacy.py audit`: no credentials in committable files; `.env` is git-ignored and mode 0600.
- `bash -n` on all `hpc/` and `deploy/` shell scripts: passed.
- `bash hpc/run_cpu.sh --fresh` and `bash hpc/run_gpu.sh --fresh`: exit 0 locally.

## Unresolved

- PostgreSQL store tests are not run locally.
- Nothing is tested on Linux, Slurm or CUDA.
