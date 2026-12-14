"""Dataset manifest: what data exists, where it came from and whether it changed.

    python src/manifest.py            # write data/manifests/dataset_manifest.json + docs/DATASET_INVENTORY.md
    python src/manifest.py --changed  # list files whose content changed since the last manifest

Each file records its storage class, origin (LIVE_API / REAL_DATASET /
SYNTHETIC / DERIVED / HUMAN / EXTERNAL_EVIDENCE), label method, row count,
SHA-256 and whether it contains post text (which decides if it may be shared).
A history line is appended on every run, so the manifest doubles as a
processing log; ``changed_files`` lets a stage skip work when its inputs are
unchanged.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import experiment_tracking as tracking  # noqa: E402
import paths  # noqa: E402

MANIFEST = paths.MANIFESTS / "dataset_manifest.json"
HISTORY = paths.MANIFESTS / "history.jsonl"
INVENTORY_MD = paths.ROOT / "docs" / "DATASET_INVENTORY.md"
TEXT_COLUMNS = {"text", "original_claim", "claim_text", "sentence", "llm_claim", "claim"}
PERSONAL_COLUMNS = {"author_id", "username", "user_name", "screen_name", "geo_coordinates", "geo_place_id",
                    "conversation_id"}
SKIP_DIRS = {"cache", "live", "processed copy", "manifests", "fusion_parts"}
MAX_HASH_BYTES = 200 * 1024 * 1024

# (path prefix or name fragment, origin, label method), first match wins.
RULES = (
    ("raw/", "REAL_DATASET", "dataset annotations (HumAID) / none"),
    ("annotations/", "HUMAN", "human reviewers"),
    ("evidence/", "EXTERNAL_EVIDENCE", "none (observations)"),
    ("evaluation/", "DERIVED", "aggregates"),
    ("exports/", "DERIVED", "aggregates"),
    ("synthetic", "SYNTHETIC", "authored"),
    ("wildfire_claims.csv", "SYNTHETIC", "authored"),
    ("humaid", "REAL_DATASET", "dataset annotations"),
    ("week3_location_test", "REAL_DATASET", "human (project annotator)"),
    ("x_raw_candidates", "LIVE_API", "none"),
    ("x_relevant", "LIVE_API", "rule filter"),
    ("x_llm", "LIVE_API", "machine (local LLM)"),
    ("x_tweets", "LIVE_API", "machine (local LLM)"),
    ("x_collect", "LIVE_API", "none"),
    ("wildfire_tweet_refs", "LIVE_API", "curated references"),
    ("claim_verification", "DERIVED", "machine (pipeline)"),
    ("satellite_", "EXTERNAL_EVIDENCE", "none (NASA FIRMS)"),
    ("firms_cache", "EXTERNAL_EVIDENCE", "none (NASA FIRMS)"),
    ("floodnet", "EXTERNAL_EVIDENCE", "none (FloodNet)"),
)


def classify(rel):
    low = rel.lower()
    for fragment, origin, method in RULES:
        if low.startswith(fragment) or fragment in low:
            return origin, method
    return "DERIVED", "machine"


def inspect(path):
    """Row count and header-based content flags for CSV / JSONL files."""
    out = {"rows": None, "contains_post_text": False, "personal_columns": []}
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            csv.field_size_limit(10 ** 9)
            with open(path, newline="", encoding="utf-8", errors="replace") as fh:
                reader = csv.reader(fh)
                header = next(reader, [])
                out["rows"] = sum(1 for _ in reader)
            cols = {c.strip().lower() for c in header}
        elif suffix == ".jsonl":
            cols, rows = set(), 0
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.strip():
                        if rows == 0:
                            first = json.loads(line)
                            cols = {str(k).lower() for k in first} if isinstance(first, dict) else set()
                        rows += 1
            out["rows"] = rows
        else:
            return out
    except (OSError, ValueError, csv.Error):
        return out
    out["contains_post_text"] = bool(cols & TEXT_COLUMNS)
    out["personal_columns"] = sorted(cols & PERSONAL_COLUMNS)
    return out


def build(data_dir=None):
    data_dir = Path(data_dir or paths.DATA)
    files = []
    for p in sorted(data_dir.rglob("*")):
        rel = p.relative_to(data_dir).as_posix()
        if not p.is_file() or p.name.startswith(".") or any(part in SKIP_DIRS for part in p.relative_to(data_dir).parts):
            continue
        if rel.startswith("raw/") and len(p.relative_to(data_dir).parts) > 2:
            continue  # raw corpus internals are summarized by their archive
        size = p.stat().st_size
        origin, method = classify(rel)
        entry = {"path": rel, "storage_class": rel.split("/")[0] if "/" in rel else "tracked_tables",
                 "origin": origin, "label_method": method, "bytes": size,
                 "sha256": tracking.file_sha256(p) if size <= MAX_HASH_BYTES else None,
                 "modified": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
                 **inspect(p)}
        entry["shareable"] = not entry["contains_post_text"] and not entry["personal_columns"] \
            and origin != "REAL_DATASET"
        files.append(entry)
    return {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git": tracking.git_commit(), "data_dir": str(data_dir), "files": files}


def changed_files(new, old):
    """Paths added, removed or modified between two manifests."""
    before = {f["path"]: f["sha256"] for f in (old or {}).get("files", [])}
    after = {f["path"]: f["sha256"] for f in new["files"]}
    return {"added": sorted(set(after) - set(before)), "removed": sorted(set(before) - set(after)),
            "modified": sorted(p for p in set(after) & set(before) if after[p] != before[p])}


def render_markdown(manifest):
    files = manifest["files"]
    lines = ["# Dataset inventory", "",
             f"Generated by `python src/manifest.py` on {manifest['generated_at']} "
             f"(git {str(manifest['git'].get('commit'))[:7]}). Counts are measured from the files, not estimated.",
             "", "Origin: LIVE_API = collected from the X API; REAL_DATASET = published research corpus; "
             "SYNTHETIC = authored test claims (never counted as real posts); DERIVED = produced by this "
             "pipeline; EXTERNAL_EVIDENCE = observations from scientific sources; HUMAN = reviewer labels.", "",
             "## Totals by storage class", "", "| Storage class | Files | Size (MB) | With post text |",
             "|---|---:|---:|---:|"]
    classes = sorted({f["storage_class"] for f in files})
    for c in classes:
        sub = [f for f in files if f["storage_class"] == c]
        lines.append(f"| {c} | {len(sub)} | {sum(f['bytes'] for f in sub) / 1e6:.1f} | "
                     f"{sum(f['contains_post_text'] for f in sub)} |")
    lines += ["", "## Files", "", "| File | Origin | Label method | Rows | Size (KB) | Post text | Personal fields | "
              "Shareable |", "|---|---|---|---:|---:|---|---|---|"]
    for f in files:
        lines.append(f"| `{f['path']}` | {f['origin']} | {f['label_method']} | "
                     f"{'' if f['rows'] is None else f['rows']} | {f['bytes'] / 1e3:.0f} | "
                     f"{'yes' if f['contains_post_text'] else 'no'} | {', '.join(f['personal_columns']) or '-'} | "
                     f"{'yes' if f['shareable'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--changed", action="store_true")
    a = ap.parse_args(argv)
    old = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else None
    new = build()
    diff = changed_files(new, old)
    if a.changed:
        print(json.dumps(diff, indent=2))
        return 0
    paths.atomic_write_json(MANIFEST, new)
    HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY, "a", encoding="utf-8") as fh:
        fh.write(paths.dumps_line({"generated_at": new["generated_at"], "git": new["git"],
                                   "files": len(new["files"]), **{k: len(v) for k, v in diff.items()}}) + "\n")
    paths.atomic_write_text(INVENTORY_MD, render_markdown(new))
    print(json.dumps({"files": len(new["files"]), "bytes": sum(f["bytes"] for f in new["files"]),
                      **{k: len(v) for k, v in diff.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
