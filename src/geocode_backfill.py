"""Backfill map coordinates for verified claims that never got geocoded.

The pipeline only resolves a location for claims it routes to a source; posts
that exit early ("Not verifiable using integrated sources", relevance filters)
keep ``latitude``/``longitude`` = null and are invisible on the map even though
their text names a place (mostly country/state level: "Jamaica", "Odisha").

This script geocodes ``location_text`` post-hoc (cache-backed Nominatim via
``src/geocode.py``) and writes coordinates back into the verification JSONL so
the evidence map can show them. Verdicts are NEVER changed - these coordinates
are display-only enrichment, marked with ``location_confidence`` 0.3-0.6 and a
limitation noting the post-hoc resolution.

    python src/geocode_backfill.py [--dry-run]
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import geocode  # noqa: E402

FILES = [ROOT / "data" / "processed" / "claim_verification.jsonl",
         ROOT / "data" / "processed" / "claim_verification_v2.jsonl"]

COARSE_TYPES = {"country", "state", "administrative", "continent"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    total_filled = 0
    for path in FILES:
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        todo = [r for r in rows
                if r.get("latitude") in (None, "") and str(r.get("location_text") or "").strip()]
        # dedupe geocode calls by location text
        uniq = {}
        for r in todo:
            uniq.setdefault(str(r["location_text"]).strip(), []).append(r)
        print(f"{path.name}: {len(todo)} records, {len(uniq)} unique locations", flush=True)

        filled = 0
        for i, (loc, members) in enumerate(uniq.items(), 1):
            try:
                cands = geocode.geocode_candidates(loc, limit=3)
            except Exception as exc:  # noqa: BLE001
                print(f"  geocode error {loc!r}: {exc}", flush=True)
                continue
            if not cands:
                continue
            top = cands[0]
            coarse = top.get("type") in COARSE_TYPES
            # ambiguous when a second candidate is nearly as important
            ambiguous = len(cands) > 1 and cands[1].get("importance", 0) > 0.7 * top.get("importance", 1)
            conf = 0.3 if coarse else (0.6 if ambiguous else 0.7)
            for r in members:
                r["latitude"] = top["latitude"]
                r["longitude"] = top["longitude"]
                r["display_name"] = top.get("display_name")
                r["location_confidence"] = conf
                r["ambiguity_status"] = "ambiguous" if ambiguous else "resolved"
                lim = r.setdefault("limitations", [])
                if isinstance(lim, list) and "Coordinates resolved post-hoc for map display only; " \
                        "the verdict was produced without them." not in lim:
                    lim.append("Coordinates resolved post-hoc for map display only; "
                               "the verdict was produced without them.")
                filled += 1
            if i % 50 == 0:
                print(f"  {i}/{len(uniq)} locations ({filled} records filled)", flush=True)

        total_filled += filled
        if not a.dry_run:
            tmp = path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False
                                        ).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
                             .replace("\x85", "\\u0085") + "\n")
            tmp.replace(path)
        print(f"{path.name}: filled {filled} records", flush=True)
    print(f"TOTAL filled: {total_filled} (dry_run={a.dry_run})")


if __name__ == "__main__":
    main()
