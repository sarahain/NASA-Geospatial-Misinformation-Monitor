# HPC readiness

Status: prepared, tested locally, **unverified on the university cluster**. The project does not need HPC to run.

## Tested locally (macOS, Apple M2)

| Item | Evidence |
|---|---|
| Shell syntax of every `hpc/*.sh` and `*.sbatch` | `bash -n` passed |
| Environment check | `python hpc/verify_env.py` → OVERALL: OK |
| CPU run | `bash hpc/run_cpu.sh --fresh` → exit 0, 200 posts through 9 stages in 5.4 s, peak 344 MB (`logs/hpc_run_cpu_local.log`) |
| GPU script fallback | `bash hpc/run_gpu.sh --fresh` → no NVIDIA GPU found, used MPS, exit 0; transformer NER 28.8 s for 200 posts |
| Device detection | `src/device.py`: cuda → mps → cpu |
| Checkpoint resume | `tests/test_week8.py::test_resume_after_interruption_skips_finished_and_repairs_truncation` |

## Not tested (needs cluster access)

- Slurm submission (`hpc/submit_pipeline.sh`, `hpc/*.sbatch`)
- CUDA execution and `requirements-hpc-gpu.txt` on Linux
- `setup_env.sh`, `transfer_data.sh`, `download_data.sh` on the cluster file system
- Outbound network access from compute nodes

## To confirm with the HPC administrator

Scheduler type, partition and account names, GPU request syntax, module names for Python and CUDA, scratch and project directory paths and quotas, whether compute nodes have internet access, and the approved data transfer method. Site settings go in `hpc/cluster.env` (copy from `cluster.env.example`; git-ignored).

Guides: `docs/HPC_DEPLOYMENT.md`, `docs/KEAN_HPC_GUIDE.md`.
