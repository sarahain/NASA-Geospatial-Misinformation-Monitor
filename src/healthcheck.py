"""Environment + data health check for laptops, Linux VMs and HPC nodes.

    python src/healthcheck.py            # human-readable
    python src/healthcheck.py --json     # machine-readable; exit code 1 if a required check fails
    python src/healthcheck.py --offline  # skip network probes (compute nodes without internet)

Never prints secret values, only whether they are set.
"""
import argparse
import importlib
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

REQUIRED = ["pandas", "requests", "yaml", "spacy", "geopy"]
OPTIONAL = ["streamlit", "folium", "plotly", "psycopg", "torch", "transformers", "sklearn"]
SECRETS = ["FIRMS_MAP_KEY", "X_BEARER_TOKEN", "USGS_API_KEY", "GOOGLE_GEOCODING_API_KEY", "DATABASE_URL"]
PROBES = {"usgs": "https://api.waterdata.usgs.gov/ogcapi/v1/collections?f=json",
          "firms": "https://firms.modaps.eosdis.nasa.gov/api/data_availability/csv/DEMO_KEY/all",
          "nominatim": "https://nominatim.openstreetmap.org/status"}


def _mod(name):
    try:
        m = importlib.import_module(name)
        return {"ok": True, "version": getattr(m, "__version__", "")}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:160]}


def check(offline=False):
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "cpus": os.cpu_count(),
           "slurm_job": os.environ.get("SLURM_JOB_ID"), "required": {m: _mod(m) for m in REQUIRED},
           "optional": {m: _mod(m) for m in OPTIONAL},
           "secrets_set": {s: bool(os.environ.get(s)) for s in SECRETS}}
    try:
        import spacy
        spacy.load("en_core_web_sm")
        out["spacy_model"] = {"ok": True}
    except Exception as exc:
        out["spacy_model"] = {"ok": False, "error": str(exc)[:160], "fix": "python -m spacy download en_core_web_sm"}
    gpu = {"nvidia_smi": bool(shutil.which("nvidia-smi"))}
    if out["optional"]["torch"]["ok"]:
        import torch
        gpu.update(cuda=torch.cuda.is_available(), devices=torch.cuda.device_count())
    out["gpu"] = gpu
    data = ROOT / "data"
    out["data"] = {p: (data / p).exists() for p in ("processed/x_llm_annotated.csv", "processed/satellite_verification.csv",
                                                     "processed/claim_verification.jsonl", "live/ingestion_status.json")}
    usage = shutil.disk_usage(ROOT)
    out["disk_free_gb"] = round(usage.free / 1e9, 1)
    for d in ("data/cache", "data/live", "logs"):
        p = ROOT / d
        p.mkdir(parents=True, exist_ok=True)
        out.setdefault("writable", {})[d] = os.access(p, os.W_OK)
    if not offline:
        import requests
        out["network"] = {}
        for name, url in PROBES.items():
            t = time.time()
            try:
                r = requests.get(url, timeout=10, headers={"User-Agent": "nasa-misinfo-monitor-healthcheck"})
                out["network"][name] = {"ok": r.status_code < 500, "status": r.status_code,
                                        "ms": int((time.time() - t) * 1000)}
            except Exception as exc:
                out["network"][name] = {"ok": False, "error": type(exc).__name__}
    out["ok"] = all(v["ok"] for v in out["required"].values()) and out["spacy_model"]["ok"] and all(
        out["writable"].values())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    r = check(offline=a.offline)
    if a.json:
        print(json.dumps(r, indent=2))
    else:
        print(f"python {r['python']} on {r['platform']} ({r['cpus']} CPUs), slurm job: {r['slurm_job']}")
        for grp in ("required", "optional"):
            for k, v in r[grp].items():
                print(f"  [{'ok' if v['ok'] else ('MISSING' if grp == 'required' else 'absent')}] {k} {v.get('version', '')}")
        print(f"  spaCy model: {'ok' if r['spacy_model']['ok'] else r['spacy_model'].get('fix')}")
        print(f"  GPU: {r['gpu']}")
        print(f"  secrets set: {', '.join(k for k, v in r['secrets_set'].items() if v) or 'none'}")
        print(f"  data files: {r['data']}")
        print(f"  writable: {r['writable']}, disk free: {r['disk_free_gb']} GB")
        for k, v in (r.get("network") or {}).items():
            print(f"  network {k}: {v}")
        print("OVERALL:", "OK" if r["ok"] else "FAIL")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
