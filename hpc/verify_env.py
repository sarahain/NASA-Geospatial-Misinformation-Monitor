#!/usr/bin/env python3
"""Lightweight environment verification for a laptop, workstation or HPC node.

Standard library only, so it runs before any dependency is installed:

    python3 hpc/verify_env.py                 # human-readable report
    python3 hpc/verify_env.py --json          # machine-readable
    python3 hpc/verify_env.py --offline       # skip network checks (compute nodes)
    python3 hpc/verify_env.py --require-gpu   # exit 1 unless a CUDA device is usable

Checks: Python version, installed dependencies, GPU visibility, CUDA / MPS
availability, memory, storage, directory permissions, scheduler commands and
network reachability of the data sources. It reads no credentials; it reports
only whether each expected variable is set.

Exit code 0 = required checks passed. Nothing here is specific to one
university: scheduler, modules and paths are detected, not assumed.

STATUS: verified on macOS (Apple Silicon). UNVERIFIED on the university HPC.
"""
import argparse
import importlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_PYTHON = (3, 10)
REQUIRED = ["pandas", "numpy", "requests", "yaml", "dotenv", "geopy", "spacy", "sklearn", "psutil", "networkx"]
OPTIONAL = ["torch", "transformers", "streamlit", "plotly", "folium", "pydeck", "matplotlib", "pyarrow",
            "langdetect", "pytest", "psycopg"]
SECRETS = ["FIRMS_MAP_KEY", "USGS_API_KEY", "X_BEARER_TOKEN"]
HOSTS = {"NASA FIRMS": "firms.modaps.eosdis.nasa.gov", "USGS Water Data": "api.waterdata.usgs.gov",
         "NWS storm reports (IEM)": "mesonet.agron.iastate.edu", "NASA POWER": "power.larc.nasa.gov",
         "Nominatim": "nominatim.openstreetmap.org", "Hugging Face": "huggingface.co", "PyPI": "pypi.org"}
SCHEDULERS = {"slurm": ["sbatch", "squeue", "srun"], "pbs": ["qsub", "qstat"], "lsf": ["bsub", "bjobs"],
              "sge": ["qconf"]}


def _module(name):
    try:
        m = importlib.import_module(name)
        return {"ok": True, "version": str(getattr(m, "__version__", ""))}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:120]}


def _run(cmd, timeout=15):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return out.returncode, (out.stdout or out.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        return 1, type(exc).__name__


def memory_gb():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total": round(vm.total / 1e9, 1), "available": round(vm.available / 1e9, 1)}
    except Exception:  # noqa: BLE001
        pass
    try:
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        return {"total": round(pages * size / 1e9, 1), "available": None}
    except (ValueError, OSError, AttributeError):
        return {"total": None, "available": None}


def gpu():
    out = {"nvidia_smi": bool(shutil.which("nvidia-smi")), "nvidia_gpus": [], "torch": None, "cuda": False,
           "cuda_devices": 0, "mps": False, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    if out["nvidia_smi"]:
        code, text = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
        out["nvidia_gpus"] = text.splitlines() if code == 0 else [f"nvidia-smi failed: {text[:80]}"]
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda"] = bool(torch.cuda.is_available())
        out["cuda_devices"] = torch.cuda.device_count() if out["cuda"] else 0
        out["torch_cuda_build"] = getattr(torch.version, "cuda", None)
        mps = getattr(torch.backends, "mps", None)
        out["mps"] = bool(mps and mps.is_available())
        if out["cuda"]:
            x = torch.ones(8, device="cuda")
            out["cuda_tensor_test"] = float(x.sum().item()) == 8.0
        elif out["mps"]:
            x = torch.ones(8, device="mps")
            out["mps_tensor_test"] = float(x.sum().item()) == 8.0
    except Exception as exc:  # noqa: BLE001
        out["torch_error"] = f"{type(exc).__name__}: {exc}"[:120]
    return out


def directories():
    data = Path(os.environ.get("MONITOR_DATA_DIR") or ROOT / "data")
    output = Path(os.environ.get("MONITOR_OUTPUT_DIR") or ROOT)
    scratch = Path(os.environ.get("MONITOR_SCRATCH_DIR") or os.environ.get("SLURM_TMPDIR")
                   or os.environ.get("TMPDIR") or "/tmp")
    out = {}
    for name, path in (("data", data), ("processed (checkpoints)", data / "processed"), ("cache", data / "cache"),
                       ("logs", output / "logs"), ("results", output / "results"), ("scratch", scratch)):
        entry = {"path": str(path), "exists": path.exists()}
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".write_test_{os.getpid()}"
            probe.write_text("ok")
            probe.unlink()
            entry["writable"] = True
            entry["free_gb"] = round(shutil.disk_usage(path).free / 1e9, 1)
        except OSError as exc:
            entry["writable"] = False
            entry["error"] = str(exc)[:100]
        out[name] = entry
    env = ROOT / ".env"
    if env.exists():
        mode = oct(env.stat().st_mode & 0o777)
        out[".env"] = {"path": str(env), "exists": True, "mode": mode,
                       "private": (env.stat().st_mode & 0o077) == 0}
    return out


def network(timeout=6):
    out = {}
    for name, host in HOSTS.items():
        t0 = time.time()
        try:
            with socket.create_connection((host, 443), timeout=timeout):
                out[name] = {"host": host, "reachable": True, "ms": int((time.time() - t0) * 1000)}
        except OSError as exc:
            out[name] = {"host": host, "reachable": False, "error": type(exc).__name__}
    return out


def check(offline=False, require_gpu=False):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    r = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(),
         "platform": platform.platform(), "machine": platform.machine(),
         "python": {"version": platform.python_version(), "executable": sys.executable,
                    "ok": sys.version_info >= MIN_PYTHON, "minimum": ".".join(map(str, MIN_PYTHON)),
                    "virtual_env": os.environ.get("VIRTUAL_ENV") or (sys.prefix != sys.base_prefix)},
         "cpus": {"logical": os.cpu_count(), "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK")},
         "memory_gb": memory_gb(),
         "required": {m: _module(m) for m in REQUIRED}, "optional": {m: _module(m) for m in OPTIONAL}}
    try:
        r["cpus"]["usable"] = len(os.sched_getaffinity(0))
    except AttributeError:
        r["cpus"]["usable"] = os.cpu_count()
    if r["required"]["spacy"]["ok"]:
        try:
            import spacy
            spacy.load("en_core_web_sm")
            r["spacy_model"] = {"ok": True}
        except Exception as exc:  # noqa: BLE001
            r["spacy_model"] = {"ok": False, "fix": "python -m spacy download en_core_web_sm", "error": str(exc)[:80]}
    else:
        r["spacy_model"] = {"ok": False, "fix": "install spacy first"}
    r["gpu"] = gpu()
    r["directories"] = directories()
    r["scheduler"] = {name: [c for c in cmds if shutil.which(c)] for name, cmds in SCHEDULERS.items()}
    r["scheduler_detected"] = [n for n, found in r["scheduler"].items() if found] or None
    r["environment_modules"] = bool(os.environ.get("MODULESHOME") or os.environ.get("LMOD_CMD"))
    r["container_runtime"] = [c for c in ("apptainer", "singularity", "docker", "podman") if shutil.which(c)]
    r["job"] = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_ARRAY_TASK_ID",
                                                "PBS_JOBID", "LSB_JOBID") if os.environ.get(k)}
    r["secrets_set"] = {k: bool(os.environ.get(k)) for k in SECRETS}
    r["offline_flags"] = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME")}
    r["network"] = "skipped (--offline)" if offline else network()
    problems = []
    if not r["python"]["ok"]:
        problems.append(f"Python {r['python']['minimum']}+ is required")
    problems += [f"missing required package: {m}" for m, v in r["required"].items() if not v["ok"]]
    if not r["spacy_model"]["ok"]:
        problems.append("spaCy model en_core_web_sm is not installed")
    problems += [f"directory not writable: {v['path']}" for k, v in r["directories"].items()
                 if k != ".env" and not v.get("writable")]
    if require_gpu and not r["gpu"]["cuda"]:
        problems.append("a CUDA device was required but is not usable from PyTorch")
    warnings = []
    if r["directories"].get(".env") and not r["directories"][".env"]["private"]:
        warnings.append(".env is readable by other users; run: chmod 600 .env")
    if not r["gpu"]["cuda"] and not r["gpu"]["mps"]:
        warnings.append("no accelerator: transformer inference will run on CPU")
    if isinstance(r["network"], dict):
        down = [n for n, v in r["network"].items() if not v["reachable"]]
        if down:
            warnings.append("unreachable (expected on compute nodes without internet): " + ", ".join(down))
    low = [v["path"] for k, v in r["directories"].items() if k != ".env" and (v.get("free_gb") or 99) < 2]
    if low:
        warnings.append("less than 2 GB free in: " + ", ".join(sorted(set(low))))
    r.update(problems=problems, warnings=warnings, ok=not problems)
    return r


def render(r):
    lines = [f"host {r['host']} | {r['platform']} | python {r['python']['version']} "
             f"({'ok' if r['python']['ok'] else 'TOO OLD'}) | venv: {bool(r['python']['virtual_env'])}",
             f"cpus: {r['cpus']} | memory GB: {r['memory_gb']}"]
    for group in ("required", "optional"):
        for name, v in r[group].items():
            state = "ok" if v["ok"] else ("MISSING" if group == "required" else "absent")
            lines.append(f"  [{state:>7}] {name} {v.get('version', '')}")
    lines.append(f"  spaCy model: {'ok' if r['spacy_model']['ok'] else r['spacy_model'].get('fix')}")
    g = r["gpu"]
    lines.append(f"gpu: nvidia-smi={g['nvidia_smi']} gpus={g['nvidia_gpus']} torch={g['torch']} cuda={g['cuda']} "
                 f"(devices {g['cuda_devices']}) mps={g['mps']}")
    for name, v in r["directories"].items():
        lines.append(f"  dir {name}: {v['path']} writable={v.get('writable', 'n/a')} free_gb={v.get('free_gb', 'n/a')}"
                     + (f" mode={v['mode']}" if "mode" in v else ""))
    lines.append(f"scheduler: {r['scheduler_detected'] or 'none found'} | modules: {r['environment_modules']} | "
                 f"containers: {r['container_runtime'] or 'none'} | job: {r['job'] or 'not in a job'}")
    lines.append("secrets set: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in r["secrets_set"].items()))
    if isinstance(r["network"], dict):
        for name, v in r["network"].items():
            lines.append(f"  net {name}: {'reachable' if v['reachable'] else 'UNREACHABLE'} ({v['host']})")
    else:
        lines.append(f"network: {r['network']}")
    for w in r["warnings"]:
        lines.append(f"WARNING: {w}")
    for p in r["problems"]:
        lines.append(f"PROBLEM: {p}")
    lines.append("OVERALL: " + ("OK" if r["ok"] else "FAIL"))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--output", help="also write the JSON report to this file")
    a = ap.parse_args(argv)
    r = check(a.offline, a.require_gpu)
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(r, indent=2) + "\n")
    print(json.dumps(r, indent=2) if a.json else render(r))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
