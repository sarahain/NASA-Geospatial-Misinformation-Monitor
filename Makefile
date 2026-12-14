# NASA Geospatial Misinformation Monitor — command shortcuts.
# `make help` lists targets. `make validate` runs the full local validation.
PY := .venv/bin/python

.PHONY: help setup check demo research experiments controls audit tests report dashboard hpc-check validate validate-all clean

help: ## list targets
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup: ## create .venv and install requirements
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

check: ## environment + data health check
	$(PY) src/healthcheck.py

demo: ## small demonstration pipeline (200 posts, offline, resumable)
	$(PY) src/pipeline.py --profile demo

research: ## full pipeline over all collected posts (offline)
	$(PY) src/pipeline.py --profile research

experiments: ## method ladder, HumAID eval, radius sweep, charts, examples
	$(PY) src/final_experiments.py all

controls: ## FIRMS threshold + negative-control experiment (uses network)
	$(PY) src/firms_controls.py

audit: ## dataset audit with provenance counts and charts
	$(PY) src/dataset_audit.py

tests: ## full pytest suite
	$(PY) -m pytest tests/ -q

report: ## regenerate audit + experiments + charts
	$(PY) src/dataset_audit.py && $(PY) src/final_experiments.py all

dashboard: ## launch the Streamlit research dashboard
	$(PY) -m streamlit run app.py

hpc-check: ## HPC environment readiness check
	$(PY) hpc/verify_env.py

validate: validate-all ## alias for the full local validation

validate-all: ## healthcheck + demo + audit + experiments + tests
	$(PY) run.py validate-all

clean: ## remove regenerable caches (keeps datasets and results)
	rm -rf data/cache/hpc_demo data/cache/hpc_research .pytest_cache
