"""Duplicate, near-duplicate and repost detection + dataset quality report.

Three levels, each reported separately:

    exact     identical text after normalization (URLs, @mentions, case,
              punctuation and whitespace removed)
    near      character n-gram TF-IDF cosine similarity >= 0.85 (templated
              alerts, lightly edited copies)
    semantic  sentence-embedding cosine >= 0.90 (optional, ``--semantic``;
              needs torch + the MiniLM weights)

Reposts are flagged by the ``RT @user:`` pattern (native retweets are already
excluded at collection time with ``-is:retweet``).

Nothing is deleted: the output assigns every post a cluster id so later stages
can keep one representative per cluster or weight by cluster size.

    python src/dedup.py [--semantic]

Outputs:
    data/processed/dedup_clusters.csv        post_id, exact/near(/semantic) cluster ids, flags
    data/evaluation/dataset_quality.json     text-free aggregate report
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paths  # noqa: E402

NEAR_THRESHOLD = 0.85
SEMANTIC_THRESHOLD = 0.90
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
REPOST_RE = re.compile(r"^\s*RT\s+@\w+", re.IGNORECASE)
NON_WORD_RE = re.compile(r"[^\w\s]", re.UNICODE)
RAW_FILES = ("x_raw_candidates.csv", "x_raw_candidates_gap.csv", "x_raw_candidates_intl.csv",
             "x_raw_candidates_recent.csv")
CLUSTERS_OUT = paths.PROCESSED / "dedup_clusters.csv"
REPORT_OUT = paths.EVALUATION / "dataset_quality.json"


def normalize(text):
    text = URL_RE.sub(" ", str(text or ""))
    text = MENTION_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text.lower())
    return " ".join(text.split())


def text_hash(text):
    return hashlib.sha1(normalize(text).encode()).hexdigest()[:16]


def is_repost(text):
    return bool(REPOST_RE.match(str(text or "")))


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def labels(self):
        return [self.find(i) for i in range(len(self.parent))]


def exact_clusters(texts):
    first = {}
    return [first.setdefault(text_hash(t), i) for i, t in enumerate(texts)]


def _neighbor_clusters(matrix, threshold, base=None):
    """Connected components of the cosine >= threshold graph (rows L2-normalized)."""
    from sklearn.neighbors import NearestNeighbors
    n = matrix.shape[0]
    uf = UnionFind(n)
    for i, j in enumerate(base or []):
        uf.union(i, j)
    if n > 1:
        nn = NearestNeighbors(radius=1.0 - threshold, metric="cosine", algorithm="brute").fit(matrix)
        for i, neighbors in enumerate(nn.radius_neighbors(matrix, return_distance=False)):
            for j in neighbors:
                if j > i:
                    uf.union(i, int(j))
    return uf.labels()


def near_clusters(texts, threshold=NEAR_THRESHOLD, base=None):
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = [normalize(t) for t in texts]
    usable = [i for i, d in enumerate(docs) if len(d) >= 10]
    labels = list(base) if base else list(range(len(texts)))
    if len(usable) < 2:
        return labels
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                             dtype=np.float32).fit_transform([docs[i] for i in usable])
    sub = _neighbor_clusters(matrix, threshold)
    uf = UnionFind(len(texts))
    for i, j in enumerate(labels):
        uf.union(i, j)
    for pos, lab in enumerate(sub):
        uf.union(usable[pos], usable[lab])
    return uf.labels()


def semantic_clusters(texts, threshold=SEMANTIC_THRESHOLD, base=None, device=None, runner=None):
    import nlp_batch
    runner = runner or nlp_batch.Runner("minilm", device=device, batch_size=64)
    return _neighbor_clusters(runner.embed([URL_RE.sub(" ", str(t or "")) for t in texts]), threshold, base)


def _stats(labels):
    sizes = Counter(labels)
    dup_groups = [s for s in sizes.values() if s > 1]
    return {"clusters": len(sizes), "groups_with_duplicates": len(dup_groups),
            "posts_in_duplicate_groups": sum(dup_groups), "redundant_posts": sum(dup_groups) - len(dup_groups),
            "largest_group": max(sizes.values(), default=0)}


def analyze(ids, texts, semantic=False, device=None):
    exact = exact_clusters(texts)
    near = near_clusters(texts, base=exact)
    out = {"n": len(ids), "unique_ids": len(set(ids)), "duplicate_ids": len(ids) - len(set(ids)),
           "empty_text": sum(not normalize(t) for t in texts), "reposts": sum(is_repost(t) for t in texts),
           "exact": _stats(exact), "near": {**_stats(near), "threshold": NEAR_THRESHOLD}}
    labels = {"exact": exact, "near": near}
    if semantic:
        sem = semantic_clusters(texts, base=near, device=device)
        out["semantic"] = {**_stats(sem), "threshold": SEMANTIC_THRESHOLD,
                           "model": "sentence-transformers/all-MiniLM-L6-v2"}
        labels["semantic"] = sem
    return out, labels


def _read(path):
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def run(semantic=False, device=None, processed=None):
    processed = Path(processed or paths.PROCESSED)
    report = {"note": "Aggregate counts only; no post text. Near/semantic clusters include exact duplicates."}
    raw, per_file = [], {}
    for name in RAW_FILES:
        if (processed / name).exists():
            rows = _read(processed / name)
            per_file[name] = len(rows)
            raw += rows
    if raw:
        stats, _ = analyze([r["post_id"] for r in raw], [r.get("text", "") for r in raw])
        report["raw_candidates"] = {**stats, "files": per_file,
                                    "origin": dict(Counter(r.get("data_origin") or "unknown" for r in raw)),
                                    "languages": dict(Counter(r.get("lang") or "unknown" for r in raw).most_common(8)),
                                    "relevance_labels": dict(Counter(r.get("relevance_label") or "none" for r in raw)),
                                    "date_range": [min((r.get("created_at") or "9")[:10] for r in raw),
                                                   max((r.get("created_at") or "0")[:10] for r in raw)]}
    ann_path = processed / "x_llm_annotated.csv"
    if ann_path.exists():
        ann = _read(ann_path)
        ids, texts = [r["post_id"] for r in ann], [r.get("text", "") for r in ann]
        stats, labels = analyze(ids, texts, semantic=semantic, device=device)
        report["annotated_posts"] = {
            **stats, "label_method": "machine (local LLM); not human-reviewed",
            "hazard_claims": sum(str(r.get("llm_is_hazard_claim")).lower() == "true" for r in ann),
            "hazard_types": dict(Counter(r.get("llm_hazard_type") or "none" for r in ann).most_common()),
            "with_location_text": sum(bool((r.get("llm_location") or "").strip()) for r in ann),
            "with_api_coordinates": sum(bool((r.get("geo_coordinates") or "").strip()) for r in ann)}
        fields = ["post_id", "is_repost"] + [f"{k}_cluster" for k in labels]
        lines = [",".join(fields)]
        for i, pid in enumerate(ids):
            lines.append(",".join([pid, str(is_repost(texts[i]))] + [ids[labels[k][i]] for k in labels]))
        paths.atomic_write_text(CLUSTERS_OUT, "\n".join(lines) + "\n")
    paths.atomic_write_json(REPORT_OUT, report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--semantic", action="store_true")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.semantic, a.device), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
