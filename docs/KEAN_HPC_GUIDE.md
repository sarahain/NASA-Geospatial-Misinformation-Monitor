# Running the monitor on Kean's HPC cluster: step by step

This guide assumes a Slurm cluster (the most common scheduler). Anything Kean has
not confirmed yet is marked **ASK**. Technical background and the local Slurm
test results are in `docs/HPC_DEPLOYMENT.md`.

## 1. Get access (one-time)

1. Ask your faculty advisor who runs research computing at Kean, and request an
   HPC account for this project.
2. Send them the questions in "Email to send" below; the answers fill the
   `CHANGE_ME` lines in `deploy/slurm/*.sbatch`.
3. Tell them the data contains public social-media posts (X API) and ask whether
   storing them on the cluster needs approval (data governance).

### Email to send

> Hello, I am an undergraduate researcher working on a NASA geospatial
> misinformation project (Python, CPU batch jobs; optional GPU). Could you tell me:
> 1. Is the scheduler Slurm? Which partition, account and QoS should I use?
> 2. Do compute nodes have outbound HTTPS (api.waterdata.usgs.gov,
>    firms.modaps.eosdis.nasa.gov, gibs.earthdata.nasa.gov)? If not, which node
>    can I use for downloads (login or data-transfer node)?
> 3. Which Python is available (`module load python/3.x`, conda), and is
>    Apptainer/Singularity installed?
> 4. GPU model, and is the syntax `--gres=gpu:1` or `--gpus=1`?
> 5. May I run a small web dashboard (Streamlit) on a node, reached through an SSH
>    tunnel, or should dashboards run elsewhere?
> 6. Home/project/scratch paths and quotas; is scratch purged?
> 7. Is PostgreSQL/PostGIS available, or should I keep files only?
> 8. Rules for storing public social-media data, and how SSH access works
>    (VPN, keys, 2FA)?
> Thank you.

## 2. Log in and copy the project

```bash
ssh YOUR_USER@HPC_LOGIN_HOST                 # ASK: host name, VPN, keys
cd /path/to/project/space                     # ASK: project or home directory
git clone https://github.com/sarahain/NASA-Geospatial-Misinformation-Monitor.git
cd NASA-Geospatial-Misinformation-Monitor
```

Private data is not in GitHub. Copy it from your Mac (run on the Mac):

```bash
rsync -av data/processed/ YOUR_USER@HPC_LOGIN_HOST:/path/to/NASA-Geospatial-Misinformation-Monitor/data/processed/
```

## 3. Set up Python (choose one)

**A. Virtual environment** (simplest):

```bash
module load python/3.11                       # ASK: exact module name
bash deploy/linux/setup_env.sh                # CPU; add --gpu for the GPU NER extra
```

**B. Apptainer container** (if the cluster prefers containers): build on your own
Linux machine or a build node, then copy the `.sif` file over:

```bash
apptainer build monitor.sif deploy/apptainer/monitor.def
scp monitor.sif YOUR_USER@HPC_LOGIN_HOST:/path/to/NASA-Geospatial-Misinformation-Monitor/
```

## 4. Add your keys

```bash
cp .env.example .env && chmod 600 .env
nano .env        # USGS_API_KEY=..., FIRMS_MAP_KEY=...
```

Never put keys in job scripts or on the command line (other users can see them).

## 5. Fill in the job scripts

In `deploy/slurm/claim_pipeline_array.sbatch` and `ingest_usgs.sbatch`, replace

```bash
##SBATCH --partition=CHANGE_ME
##SBATCH --account=CHANGE_ME
```

with the real names, and remove one `#` so they become `#SBATCH`.

## 6. Check, then run

```bash
python src/healthcheck.py                     # all checks should say OK
mkdir -p logs
sbatch deploy/slurm/ingest_usgs.sbatch        # needs internet (step 1, question 2)
sbatch deploy/slurm/claim_pipeline_array.sbatch
# with the container instead of .venv:
MONITOR_SIF=$PWD/monitor.sif sbatch deploy/slurm/claim_pipeline_array.sbatch
```

If compute nodes have no internet, run the ingestion commands on the node Kean
names for downloads; the claim jobs then use the cached responses.

## 7. Watch the jobs

```bash
squeue -u $USER                               # running / waiting
tail -f logs/claim-verify_<JOBID>_0.out       # progress of task 0
sacct -j <JOBID> --format=JobID,State,Elapsed,MaxRSS   # after it ends (if accounting is on)
```

A job that stops (time limit, quota, node failure) can be resubmitted with the
same command: every task continues after its last saved post.

## 8. Combine the results and view them

```bash
cat data/processed/claim_verification.shard*.jsonl > data/processed/claim_verification.jsonl
```

Copy the result back to your Mac and open the dashboard there:

```bash
rsync -av YOUR_USER@HPC_LOGIN_HOST:/path/to/NASA-Geospatial-Misinformation-Monitor/data/processed/claim_verification.jsonl data/processed/
.venv/bin/streamlit run app.py
```

Only if Kean allows it (question 5): run `bash deploy/linux/run_dashboard.sh` on
the node they name and open it through a tunnel, e.g.
`ssh -L 8501:NODE:8501 YOUR_USER@HPC_LOGIN_HOST`, then http://localhost:8501.

## Status

| Item | State |
|---|---|
| Job scripts, container, setup scripts | ready; tested on a single-node Slurm 21.08.5 test system (`docs/HPC_DEPLOYMENT.md`) |
| Partition / account / modules / internet | **ASK** Kean |
| Run on Kean hardware | not done yet |
