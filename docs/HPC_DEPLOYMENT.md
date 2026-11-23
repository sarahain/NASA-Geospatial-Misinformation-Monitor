# HPC and Linux VM deployment

Step-by-step instructions for Kean (access request email, setup, submit, monitor): `docs/KEAN_HPC_GUIDE.md`.

Nothing here assumes a particular GPU, Linux distribution, scheduler policy or
hosting permission. No remote system was modified; all files were tested locally
(Ubuntu 22.04, Python 3.10, 2 CPUs, no GPU).

## What runs where

| Workload | Needs | Suitable place |
|---|---|---|
| `claim_pipeline.py` batch | CPU, ~0.8 GB RAM, outbound HTTPS to USGS/FIRMS | compute node *if it has internet*, else login/VM |
| `ingest_jobs.py` (USGS/FIRMS) | outbound HTTPS, <0.5 GB | VM cron, login node cron, or `scrontab` |
| Transformer NER (optional) | CPU works; GPU optional | GPU node via `deploy/slurm/ner_gpu.sbatch` |
| Streamlit dashboard | long-running web process | **VM or Open OnDemand**, not batch compute nodes |
| PostGIS | persistent service | VM / departmental DB server |

## Files

| File | Purpose |
|---|---|
| `requirements-core.txt` | CPU-only runtime (no torch); `requirements-gpu.txt` adds torch/transformers |
| `deploy/linux/setup_env.sh [--gpu]` | creates `.venv`, installs deps + spaCy model, writes `requirements-lock.txt`, creates `.env` with `chmod 600`, runs health check |
| `deploy/linux/run_batch.sh` | healthcheck -> USGS/FIRMS ingestion -> claim pipeline -> optional PostGIS load, logged to `logs/` |
| `deploy/linux/run_dashboard.sh` | Streamlit bound to 127.0.0.1 (use an SSH tunnel) |
| `deploy/linux/crontab.example` | ingestion cadence for a VM |
| `deploy/slurm/claim_pipeline_array.sbatch` | 4-task array, 2 CPU / 4 GB / 2 h each, `--requeue`, per-shard output |
| `deploy/slurm/ingest_usgs.sbatch` | one-shot ingestion job |
| `deploy/slurm/ner_gpu.sbatch` | optional GPU NER (`NLP_DEVICE=cuda`) |
| `deploy/apptainer/monitor.def` | Apptainer/Singularity image (CPU) |
| `deploy/docker/Dockerfile`, `deploy/docker-compose.yml`, `.dockerignore` | VM stack: dashboard + PostGIS + ingestion loop |
| `src/healthcheck.py [--offline] [--json]` | Python/deps/spaCy/GPU/secrets-set/data/disk/network checks; exit 1 on failure |

## Quick start (Linux VM)

```bash
git clone https://github.com/sarahain/NASA-Geospatial-Misinformation-Monitor && cd NASA-Geospatial-Misinformation-Monitor
bash deploy/linux/setup_env.sh          # add --gpu on a CUDA machine
nano .env                               # FIRMS_MAP_KEY, X_BEARER_TOKEN, optional USGS_API_KEY
# copy the git-ignored data/processed/ from the research laptop (scp/rsync over SSH)
bash deploy/linux/run_batch.sh --limit 200
bash deploy/linux/run_dashboard.sh      # then on your laptop: ssh -L 8501:localhost:8501 user@vm
```

Docker Compose alternative: set `POSTGRES_PASSWORD` in `.env`, then
`docker compose -f deploy/docker-compose.yml up -d --build`.
The image built locally in this session (`docker build -f deploy/docker/Dockerfile .`).

## Slurm

```bash
sbatch deploy/slurm/ingest_usgs.sbatch
sbatch deploy/slurm/claim_pipeline_array.sbatch
cat data/processed/claim_verification.shard*.jsonl > data/processed/claim_verification.jsonl
```

Edit the commented `--partition/--account` lines. Jobs are restartable: a killed
or requeued task resumes after its last written record.

To run inside the Apptainer image instead of `.venv`, set `MONITOR_SIF`:

```bash
apptainer build monitor.sif deploy/apptainer/monitor.def
MONITOR_SIF=$PWD/monitor.sif sbatch deploy/slurm/claim_pipeline_array.sbatch
MONITOR_SIF=$PWD/monitor.sif sbatch deploy/slurm/ingest_usgs.sbatch
```

If Docker Hub rate-limits the base image (`toomanyrequests`), change `From:` in
the `.def` to `mirror.gcr.io/library/python:3.11-slim`.

### Local Slurm validation (single-node Slurm 21.08.5, 2 CPU, Ubuntu 22.04, 2026-11-23)

These were run on a development VM, **not** on Kean infrastructure.

| Job | Mode | Result |
|---|---|---|
| `claim_pipeline_array.sbatch --input tests/fixtures/synthetic_posts.csv` | `.venv` | 4 array tasks, exit 0, 2 posts each, ~2.6 s wall / 0.78 GB peak RSS per task |
| same, resubmitted | `.venv` | every task reported `already_done: 2, todo: 0` (resume works) |
| shard merge (`cat ... shard*.jsonl`) | - | 8 records, 8 unique claim IDs |
| `claim_pipeline_array.sbatch` | Apptainer 1.3.6 image | 4 tasks, exit 0, same verdicts as `.venv` |
| `ingest_usgs.sbatch` | `.venv` and Apptainer | live USGS continuous data for NJ + NYC written; FIRMS reported `no_key` (no key on the VM) |
| `ner_gpu.sbatch` | no GPU node | rejected by `sbatch` (`Invalid generic resource`) as expected; forced onto CPU with `--gres=none`, the script ran and stopped because the HumAID corpus (`data/raw/events_set1`) is not on the VM |

Gotcha seen on this VM: `slurmd` crashed with SIGFPE during hardware detection
(hwloc). Setting `HWLOC_SYNTHETIC="package:1 core:2 pu:1"` in
`/etc/default/slurmd` fixed it. Kean's admins will not need this on real nodes.

## GPU vs CPU

The rule classifier, date extraction, USGS/FIRMS matching and spaCy small model
are CPU-bound and fast; the pipeline is dominated by network latency, not compute.
A GPU only helps the optional transformer NER (`dslim/bert-base-NER`, ~110 M
parameters) on large re-annotation batches. Default `NLP_DEVICE=cpu`;
`NLP_DEVICE=cuda` fails loudly if no GPU is visible; `auto` uses one if present.

## Measured resources (this VM, 2026-11-19)

| Run | Wall time | Peak RSS |
|---|---|---|
| `claim_pipeline.py` on 8 synthetic posts (4 live USGS lookups) | 3.1 s total (1.3 s processing) | 0.77 GB (spaCy/pandas import dominated) |
| `ingest_jobs.py usgs-continuous` (NJ) | < 1 s | - |
| `db_store.py load-live` (4,076 stations, 1,080 obs) | 0.3 s | - |
| Full test suite | see `docs/TEST_RESULTS.md` | - |

Extrapolation for the 3,329-post collection: most posts end at classification or
"not integrated"; USGS lookups are ~0.1-0.9 s each (cached afterwards). Expect
minutes, not hours, for a CPU run - FIRMS rate limits (5,000 transactions /
10 min per key) are the binding constraint for wildfire posts.

## Security

- Tokens only in `.env` (`chmod 600`, in `$HOME`), never on command lines
  (visible in `ps` / Slurm accounting) and never in job scripts.
- `data/processed/` holds real post text: keep it in a private directory, never in
  world-readable scratch; do not publish the PostGIS database.
- The dashboard binds to localhost; expose it only through SSH tunnels, Open
  OnDemand, or a TLS reverse proxy with authentication.
- `.dockerignore` keeps `.env`, `.venv` and real data out of images.

## Unknown Kean infrastructure details (to confirm with Kean IT / research computing)

1. Scheduler (Slurm assumed by the scripts) and partition/account/QoS names.
2. Whether compute nodes have outbound internet (USGS, FIRMS, Nominatim, Hugging Face).
3. Python module names / whether conda or Apptainer is provided.
4. GPU models, CUDA driver version, and `--gres` syntax.
5. Whether long-running web services are allowed (Open OnDemand? VM only?).
6. Whether `scrontab` or user crontabs are enabled on login nodes.
7. Storage quotas, purge policy on scratch, and backups for `data/processed/`.
8. Availability of a PostgreSQL/PostGIS server or permission to run one.
9. Data-governance rules for storing social-media text on university systems.
10. SSH access model (VPN, bastion host, key-only auth).
