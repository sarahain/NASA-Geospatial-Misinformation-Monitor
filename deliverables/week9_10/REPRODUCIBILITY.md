# Reproducibility

```bash
# install
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m spacy download en_core_web_sm
cp .env.example .env      # add FIRMS_MAP_KEY, X_BEARER_TOKEN, USGS_API_KEY; chmod 600 .env

# everything below is also available as `make <target>`
python run.py check          # environment and data check
python run.py demo           # 200-post pipeline, offline
python run.py research       # all posts, offline
python run.py audit          # dataset counts and charts
python run.py experiments    # ladder, event classification, radius, examples, charts
python run.py controls       # FIRMS negative controls (network, ~20 min, cached)
python run.py tests          # pytest
python run.py dashboard      # http://localhost:8501
python run.py hpc-check      # hpc/verify_env.py
python run.py validate-all   # check + demo + audit + experiments + tests
```

Future HPC run: `bash hpc/setup_env.sh`, `python hpc/verify_env.py`, `bash hpc/run_cpu.sh` or `bash hpc/submit_pipeline.sh` after filling `hpc/cluster.env`.

## What a clean checkout can and cannot reproduce

Post text is not in Git (X terms, HumAID licence). A clean checkout has the code, tests, configuration, post ids and aggregate result files. Re-running the pipeline needs the posts to be re-hydrated from ids with an X API key, and HumAID to be downloaded from its authors. FIRMS results may change slightly if NASA reprocesses the archive. Each experiment run is recorded with config and git commit in `experiments/runs/`. Fusion settings are in `configs/fusion.yaml`; random seeds are fixed at 0.
