"""Connection status of every external service, measured at run time.

    python src/api_status.py [--offline]

Writes data/evaluation/api_status.json and docs/API_STATUS.md. Only free
endpoints are probed; the paid X API is never called (token presence only).
Secret values are never printed.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import evidence_adapters as ea  # noqa: E402
import paths  # noqa: E402

OUT_JSON = paths.EVALUATION / "api_status.json"
OUT_MD = paths.ROOT / "docs" / "API_STATUS.md"


def _probe(url, timeout=15):
    import requests
    t0 = time.time()
    try:
        r = requests.get(url, timeout=timeout, headers=ea.USER_AGENT)
        return ("connected" if r.status_code < 400 else "error", f"HTTP {r.status_code}",
                int((time.time() - t0) * 1000))
    except Exception as exc:  # noqa: BLE001
        return "unreachable", type(exc).__name__, None


def other_services(offline=False):
    def keyed(name, envs, purpose, note=""):
        missing = [e for e in envs if not os.environ.get(e)]
        return {"service": name, "purpose": purpose, "credentials": ", ".join(envs),
                "state": "credentials set (not called)" if not missing else "blocked: credentials missing",
                "note": note}
    rows = [
        keyed("X API v2 (recent + full-archive search)", ["X_BEARER_TOKEN"], "post collection",
              "paid per post returned; no request is made by this check; full-archive access unconfirmed"),
        keyed("TikTok Research API", ["TIKTOK_CLIENT_KEY", "TIKTOK_CLIENT_SECRET"], "post collection",
              "adapter only; research access not approved"),
        keyed("Google Geocoding", ["GOOGLE_GEOCODING_API_KEY"], "geocoding fallback", "optional"),
        keyed("PostGIS", ["DATABASE_URL"], "spatial database", "optional; files are the default store"),
    ]
    probes = (("OpenStreetMap Nominatim", "https://nominatim.openstreetmap.org/status", "geocoding"),
              ("Ollama (local LLM)", os.environ.get("OLLAMA_HOST") or "http://localhost:11434/api/tags",
               "machine annotation of posts"),
              ("Hugging Face Hub", "https://huggingface.co/api/models/dslim/bert-base-NER", "model weights"))
    for name, url, purpose in probes:
        state, note, ms = ("not probed (offline)", "", None) if offline else _probe(url)
        rows.append({"service": name, "purpose": purpose, "credentials": "none", "state": state, "note": note,
                     "latency_ms": ms})
    return rows


def render(status):
    lines = ["# API and evidence-source status", "",
             f"Measured by `python src/api_status.py` at {status['checked_at']}. `connected` means a live request "
             "succeeded at that moment; `blocked` means credentials are missing; `not implemented` means only the "
             "interface exists. Re-run the script to refresh.", "", "## Evidence sources", "",
             "| Source | Product | Independence group | Categories | State | Credentials | Note |",
             "|---|---|---|---|---|---|---|"]
    for r in status["evidence_sources"]:
        lines.append(f"| {r['source']} | {r['product']} | {r['independence_group']} | {r['categories']} | "
                     f"{r['state']} | {r['credentials']} | {r.get('note', '')} |")
    lines += ["", "## Other services", "", "| Service | Purpose | State | Credentials | Note |", "|---|---|---|---|---|"]
    for r in status["other_services"]:
        lines.append(f"| {r['service']} | {r['purpose']} | {r['state']} | {r['credentials']} | {r.get('note', '')} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv
        load_dotenv(paths.ROOT / ".env")
    except ImportError:
        pass
    status = {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "evidence_sources": ea.source_status(offline=a.offline),
              "other_services": other_services(offline=a.offline)}
    paths.atomic_write_json(OUT_JSON, status)
    paths.atomic_write_text(OUT_MD, render(status))
    for r in status["evidence_sources"] + status["other_services"]:
        print(f"{r.get('source') or r.get('service'):48s} {r['state']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
