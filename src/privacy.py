"""Privacy and security helpers for a university research system.

    pseudonymize(author_id)        keyed hash; the key never leaves the machine
    generalize(lat, lon)           coordinates rounded to ~11 km for public output
    public_events_geojson(graph)   event-level export: no post ids, text or authors
    scan_for_secrets(files)        credential patterns in files that would be committed
    redact(text)                   mask credentials before logging

    python src/privacy.py audit     # personal fields per file + tracked-file secret scan
    python src/privacy.py export    # data/exports/events_public.geojson
"""
import argparse
import hashlib
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths  # noqa: E402

SALT_FILE = paths.DATA / ".pseudonym_salt"
PUBLIC_DECIMALS = 1
EXPORT = paths.EXPORTS / "events_public.geojson"
SECRET_PATTERNS = {
    "x_bearer_token": re.compile(r"AAAAAAAAAAAAAAAAAAAAA[A-Za-z0-9%]{40,}"),
    "assigned_credential": re.compile(
        r"(?i)\b([A-Z0-9_]*(?:API_KEY|MAP_KEY|BEARER_TOKEN|SECRET|PASSWORD|TOKEN))\s*[=:]\s*['\"]?([A-Za-z0-9_\-%/+]{16,})"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "postgres_url_with_password": re.compile(r"postgres(?:ql)?://[^:\s/]+:[^@\s]{3,}@"),
}
# Not credentials: documented placeholders, ${VAR} interpolation and the throwaway
# password of the local test database container (docs/DATA_PIPELINE.md).
PLACEHOLDERS = ("change_me", "changeme", "your_", "example", "xxxx", "placeholder", "<", "user:pass", "${",
                ":devpass@")


def _salt():
    env = os.environ.get("MONITOR_PSEUDONYM_SALT")
    if env:
        return env.encode()
    if not SALT_FILE.exists():
        SALT_FILE.parent.mkdir(parents=True, exist_ok=True)
        SALT_FILE.write_text(secrets.token_hex(32))
        os.chmod(SALT_FILE, 0o600)
    return SALT_FILE.read_text().strip().encode()


def pseudonymize(value, salt=None):
    """Stable keyed pseudonym (HMAC-SHA256). Without the key the original
    identifier cannot be recovered or re-derived."""
    if value in (None, ""):
        return ""
    return "u_" + hmac.new(salt or _salt(), str(value).encode(), hashlib.sha256).hexdigest()[:16]


def generalize(lat, lon, decimals=PUBLIC_DECIMALS):
    return round(float(lat), decimals), round(float(lon), decimals)


def redact(text):
    out = str(text)
    for pattern in SECRET_PATTERNS.values():
        out = pattern.sub(lambda m: m.group(0)[:6] + "[REDACTED]", out)
    return out


def scan_text(text):
    hits = []
    for name, pattern in SECRET_PATTERNS.items():
        for m in pattern.finditer(text):
            value = m.group(m.lastindex or 0)
            if any(p in value.lower() for p in PLACEHOLDERS):
                continue
            if name == "assigned_credential" and (text[m.end():m.end() + 1] in ("(", ".", "[")
                                                  or len(set(value)) <= 1):
                continue    # a function call / attribute on the right-hand side, or a constant filler string
            hits.append({"pattern": name, "line": text.count("\n", 0, m.start()) + 1})
    return hits


def tracked_files(root=None):
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=root or paths.ROOT,
                         capture_output=True, text=True, timeout=30)
    return [l for l in out.stdout.splitlines() if l.strip()]


def scan_for_secrets(files=None, root=None):
    """Credential-like strings in files git would commit (tracked + untracked, not ignored)."""
    root = Path(root or paths.ROOT)
    findings = []
    for rel in files if files is not None else tracked_files(root):
        p = root / rel
        if not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        findings += [{"file": rel, **h} for h in scan_text(text)]
    return findings


def public_events_geojson(graph):
    """Event-level features only: generalized centroid, hazard, claim and
    verdict counts, date range. No post ids, post text, authors or exact
    claim coordinates."""
    features = []
    for node, d in graph.nodes(data=True):
        if d.get("kind") != "event" or d.get("latitude") is None or (d.get("n_claims") or 0) < 2:
            continue
        lat, lon = generalize(d["latitude"], d["longitude"])
        features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                         "properties": {"category": d.get("category"), "claims": d.get("n_claims"),
                                        "first_date": d.get("first_date"), "last_date": d.get("last_date"),
                                        "verdicts": d.get("verdicts")}})
    return {"type": "FeatureCollection",
            "note": "Automated assessments of claims about events; not statements about any person. "
                    "Coordinates rounded to 0.1 degrees; events with a single claim are omitted.",
            "features": features}


def audit():
    import manifest
    m = manifest.build()
    return {"files_with_post_text": [f["path"] for f in m["files"] if f["contains_post_text"]],
            "files_with_personal_fields": {f["path"]: f["personal_columns"] for f in m["files"] if f["personal_columns"]},
            "secret_findings_in_committable_files": scan_for_secrets(),
            "env_file_ignored": subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=paths.ROOT).returncode == 0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["audit", "export"])
    a = ap.parse_args(argv)
    if a.command == "audit":
        print(json.dumps(audit(), indent=2))
        return 0
    import evidence_graph
    geo = public_events_geojson(evidence_graph.load())
    paths.atomic_write_json(EXPORT, geo)
    print(f"{len(geo['features'])} events -> {EXPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
