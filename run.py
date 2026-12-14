#!/usr/bin/env python3
"""One-command interface for the NASA Geospatial Misinformation Monitor.

    python run.py setup          # install dependencies into .venv
    python run.py check          # environment + data health check
    python run.py demo           # small demonstration pipeline run (200 posts, offline)
    python run.py research       # full pipeline over all collected posts (offline)
    python run.py experiments    # method ladder, HumAID event eval, radius sweep, charts
    python run.py controls       # FIRMS threshold + negative-control experiment (network)
    python run.py audit          # dataset audit -> results/week9_10/dataset_audit.*
    python run.py tests          # full pytest suite
    python run.py report         # regenerate experiments + audit + examples
    python run.py dashboard      # launch the Streamlit dashboard
    python run.py hpc-check      # HPC environment readiness (hpc/verify_env.py)
    python run.py validate-all   # check + demo + experiments + audit + tests

Everything except `controls`, `dashboard` and network probes runs offline using
cached data; API keys are only needed for live collection or fresh evidence.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "bin" / "python"
if not PY.exists():
    PY = Path(sys.executable)


def sh(cmd, **kw):
    print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    env = dict(os.environ)
    env.setdefault("PYTHONPATH", str(ROOT / "src"))
    return subprocess.call([str(c) for c in cmd], cwd=ROOT, env=env, **kw)


def py(*args):
    return sh([PY, *args])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["setup", "check", "demo", "research", "experiments",
                                        "controls", "audit", "tests", "report", "dashboard",
                                        "hpc-check", "validate-all"])
    ap.add_argument("args", nargs=argparse.REMAINDER, help="extra args for the underlying command")
    a = ap.parse_args(argv)
    c, extra = a.command, a.args

    if c == "setup":
        return sh([sys.executable, "-m", "venv", ".venv"]) or sh(
            [PY, "-m", "pip", "install", "-r", "requirements.txt"])
    if c == "check":
        return py("src/healthcheck.py", *extra)
    if c == "demo":
        return py("src/pipeline.py", "--profile", "demo", *extra)
    if c == "research":
        return py("src/pipeline.py", "--profile", "research", *extra)
    if c == "experiments":
        return py("src/final_experiments.py", "all", *extra)
    if c == "controls":
        return py("src/firms_controls.py", *extra)
    if c == "audit":
        return py("src/dataset_audit.py", *extra)
    if c == "tests":
        return py("-m", "pytest", "tests/", "-q", *extra)
    if c == "report":
        rc = py("src/dataset_audit.py")
        rc |= py("src/final_experiments.py", "all")
        return rc
    if c == "dashboard":
        port = extra[extra.index("--server.port") + 1] if "--server.port" in extra else "8501"
        return sh([PY, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                   "--server.port", port, *[x for x in extra if not x.startswith("--server.port")]])
    if c == "hpc-check":
        return py("hpc/verify_env.py", *extra)
    if c == "validate-all":
        steps = [("healthcheck", lambda: py("src/healthcheck.py")),
                 ("demo pipeline", lambda: py("src/pipeline.py", "--profile", "demo")),
                 ("dataset audit", lambda: py("src/dataset_audit.py")),
                 ("experiments", lambda: py("src/final_experiments.py", "all")),
                 ("tests", lambda: py("-m", "pytest", "tests/", "-q"))]
        failed = []
        for name, fn in steps:
            print(f"\n===== validate-all: {name} =====")
            if fn() != 0:
                failed.append(name)
        print("\n===== validate-all summary =====")
        print("FAILED: " + ", ".join(failed) if failed else "ALL STEPS PASSED")
        return 1 if failed else 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
