# Weeks 9–10 progress report

## Starting point

Weeks 1–8 had produced the collection scripts, NER and geocoding, FIRMS/USGS/weather verification, the evidence adapters and fusion engine, the scientific evaluation module, HPC scripts and a Streamlit dashboard. Most Week 7–8 work was uncommitted. The test suite had one failing test and hung.

## Done in Weeks 9–10

- Fixed the test hang, a stale dashboard cache, geocode cache entries written on network failure, and secret-scan false positives.
- Added six verification outcomes with explanations (`src/verification_outcomes.py`).
- Added a unified nine-stage checkpointed pipeline with demo and research profiles (`src/pipeline.py`, `configs/pipeline.yaml`).
- Added a dataset audit (`src/dataset_audit.py`).
- Ran the method ladder, radius sensitivity, HumAID event classification and FIRMS negative controls (`src/final_experiments.py`, `src/firms_controls.py`).
- Added what-if analysis (`src/whatif.py`) and four dashboard pages (`dashboard/final.py`, `views/overview_final.py`, `investigate.py`, `results.py`, `limitations.py`).
- Added `hpc/verify_env.py`, ran the CPU and GPU scripts locally.
- Added `run.py` and a `Makefile`, 22 new tests (`tests/test_week9_10.py`).

## Results

See EXPERIMENTAL_RESULTS.md.

## Blocked

- Human review of the 200-claim queue (needs two reviewers).
- Execution on the university HPC (connectivity unresolved).

## Next steps

1. Annotate the review queue and compute agreement and accuracy with `src/scientific_eval.py`.
2. Add a persistence check for fire matches (discount places that also match on control dates).
3. Run the Slurm pipeline once cluster access works.
