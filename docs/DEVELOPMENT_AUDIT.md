# Development audit (Weeks 5-6 start)

Audit of the repository before the Weeks 5-6 upgrades (2026-11-19), done on a
fresh clone of `main` at `c8d4296`. Nothing was deleted or rewritten; every new
capability was added beside the existing modules.

## Baseline

- `python -m pytest -q` -> **142 passed** before any change.
- Streamlit app (`app.py`) with 11 pages, all rendering under `streamlit.testing.AppTest`.
- Real data (3,329 X posts, LLM annotations, FIRMS verification) lives in the
  git-ignored `data/processed/` on the author's machine; the public repo carries
  only text-free aggregates (`data/evaluation/`).

## Inventory

| Area | Existing components | State found |
|---|---|---|
| Frontend | Streamlit multipage app: `app.py`, `views/*.py` (one-liners), `dashboard/{data,maps,pages,live,shell}.py` | Working; dark theme in `.streamlit/config.toml` |
| Maps | Folium (`dashboard/maps.py`: Esri dark/hillshade basemaps, NASA GIBS imagery, claim markers, FIRMS pixels, legends, clustering), PyDeck 3D terrain (`dashboard/live.py`) | Working but **split across three pages** (Live fire map, Claims map, Check a claim); no water data |
| Backend | No server; Python batch scripts in `src/` | No Flask service exists |
| NASA | `src/firms.py` (Area API, NRT vs SP archive selection, data-availability table, all VIIRS/MODIS/Landsat/GOES products), `src/satellite_verification.py` (VIIRS+MODIS, 25 km / 48 h), `src/sensor_comparison.py`, NASA GIBS tiles | Working; no retry/backoff, no incremental store, no update-status record |
| GLOBE | Named in the title and docs only | **No GLOBE connector exists** |
| Social media | `src/x_ingestion.py` (official X API v2, dedupe by post ID, checkpointing), `src/humaid_loader.py`, `src/crisismmd_loader.py`, scraped/curated loaders | Working; ~3.3k posts collected |
| NLP | spaCy `en_core_web_sm` NER (`src/ner.py`), optional HF `dslim/bert-base-NER` (`src/ner_methods.py`), location resolution (`src/location_resolution.py`), relevance filter (`src/relevance_filter.py`), local-LLM annotation (`src/llm_annotate.py`) | Working; **environmental terms hard-coded** in `relevance_filter.py`; no date extraction (post time used as event time) |
| Verification | Wildfire only (FIRMS). Taxonomy `config/claim_taxonomy.json` marks flood/drought/air quality/deforestation "planned" | Non-fire claims ended as `NOT_APPLICABLE_NON_FIRE` |
| Database | `database/schema.sql` (claims, locations, satellite_detections, evidence_matches, GiST indexes), `queries.sql` | **Not wired into any code**; no migrations |
| Evaluation | `src/research_evaluation.py`, Week 3 NER evaluation | No human truth labels -> no accuracy claimed (correct) |
| Tests | 142 tests (FIRMS mocked, geocoder mocked, dashboard AppTest) | Passing |
| Deployment | `requirements.txt` only | No HPC/Linux/Docker material |

## Live vs cached vs historical (as found)

- *Live*: the Live fire map queries FIRMS at page load (key required).
- *Cached*: FIRMS responses in `data/processed/firms_cache.json`; geocodes in `data/geocode_cache.json`.
- *Historical*: the annotated X collection and its verification CSV.
- Missing: any record of *when* a source last refreshed successfully vs the
  timestamp of its newest observation.

## Gaps addressed in Weeks 5-6

1. No water / hydrology data -> USGS Water Data OGC API v1 connector (`src/usgs_water.py`).
2. Maps split across pages -> `Unified map` page (`dashboard/unified.py`).
3. Hard-coded terms -> `config/environmental_terms.yaml` + `src/env_terms.py`.
4. Event date = post date -> `src/date_extraction.py`.
5. Only wildfire verifiable -> `src/water_verification.py` + `src/claim_pipeline.py` (5-category verdicts).
6. No ingestion status -> `src/ingest_jobs.py` with `ingestion_status.json`.
7. PostGIS unused -> `database/migrations/002_*.sql` + `src/db_store.py` (tested on PostGIS 16-3.4).
8. No deployment path -> `deploy/` (Slurm, Linux, Apptainer, Docker Compose) + `src/healthcheck.py`.

## Preserved untouched

All original data, annotations, notebooks, evaluation CSVs, the FIRMS
verification pipeline and its verdict vocabulary, the 11 existing dashboard
pages and their tests. Changes to existing files are additive:
`app.py` (4 new nav entries), `dashboard/maps.py` (`prefer_canvas` parameter,
default unchanged), `src/ner_methods.py` (`NLP_DEVICE` selection, default CPU),
`requirements.txt`, `.env.example`, `.gitignore`, `tests/test_dashboard.py`.
