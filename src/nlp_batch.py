"""Configurable batch NLP inference: location NER and sentence embeddings.

Each model runs independently so models can be compared on the same data:

    python src/nlp_batch.py compare                       # NER models on the 100 labelled tweets
    python src/nlp_batch.py ner   --model bert_base_ner --device auto --batch-size 32
    python src/nlp_batch.py embed --model minilm --device cuda --batch-size 128

``--device`` is auto | cuda | mps | cpu (see ``device.py``). Set
``HF_HUB_OFFLINE=1`` on nodes without internet; weights must then already be
in ``HF_HOME``. Outputs carry ids only, never post text.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import device as dev  # noqa: E402
import experiment_tracking as tracking  # noqa: E402
import paths  # noqa: E402

MODELS = {
    "spacy_sm": {"kind": "spacy", "name": "en_core_web_sm", "params_m": 12},
    "distilbert_ner": {"kind": "hf_ner", "name": "dslim/distilbert-NER", "params_m": 66},
    "bert_base_ner": {"kind": "hf_ner", "name": "dslim/bert-base-NER", "params_m": 108},
    "minilm": {"kind": "hf_embed", "name": "sentence-transformers/all-MiniLM-L6-v2", "params_m": 23},
}
SPACY_LABELS = {"GPE", "LOC", "FAC"}
HF_LABELS = {"LOC"}
DEFAULT_INPUT = paths.PROCESSED / "x_llm_annotated.csv"
LABELLED = paths.DATA / "week3_location_test_hydrated.csv"


def read_posts(path=DEFAULT_INPUT, limit=None, id_col="post_id", text_col="text"):
    csv.field_size_limit(10 ** 9)
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [(r[id_col], r.get(text_col) or "") for r in csv.DictReader(fh)]
    return rows[:limit] if limit else rows


def _batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _unique(seq):
    seen, out = set(), []
    for s in seq:
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


class Runner:
    """Loads one model and exposes ``locations(texts)`` or ``embed(texts)``."""

    def __init__(self, model="spacy_sm", device=None, batch_size=32, n_process=1):
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
        self.key, self.spec = model, MODELS[model]
        self.batch_size, self.n_process = batch_size, n_process
        self.device = "cpu" if self.spec["kind"] == "spacy" else dev.resolve_device(device)
        t0 = time.perf_counter()
        if self.spec["kind"] == "spacy":
            import spacy
            self.nlp = spacy.load(self.spec["name"], disable=["lemmatizer"])
        elif self.spec["kind"] == "hf_ner":
            from transformers import pipeline
            self.pipe = pipeline("ner", model=self.spec["name"], aggregation_strategy="simple", device=self.device)
        else:
            import torch
            from transformers import AutoModel, AutoTokenizer
            self.torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(self.spec["name"])
            self.model = AutoModel.from_pretrained(self.spec["name"]).to(self.device).eval()
        self.load_seconds = round(time.perf_counter() - t0, 3)

    def locations(self, texts):
        if self.spec["kind"] == "spacy":
            docs = self.nlp.pipe(texts, batch_size=self.batch_size, n_process=self.n_process)
            return [_unique([e.text for e in d.ents if e.label_ in SPACY_LABELS]) for d in docs]
        if self.spec["kind"] != "hf_ner":
            raise ValueError(f"{self.key} is not an NER model")
        out = []
        for batch in _batches(list(texts), self.batch_size):
            for ents in self.pipe(batch, batch_size=self.batch_size):
                out.append(_unique([e["word"].strip() for e in ents
                                    if e.get("entity_group") in HF_LABELS and e["word"].strip()]))
        return out

    def embed(self, texts, max_length=128):
        """L2-normalized mean-pooled sentence embeddings (numpy float32)."""
        if self.spec["kind"] != "hf_embed":
            raise ValueError(f"{self.key} is not an embedding model")
        import numpy as np
        torch, chunks = self.torch, []
        with torch.no_grad():
            for batch in _batches(list(texts), self.batch_size):
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=max_length,
                                     return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                chunks.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
        return np.concatenate(chunks).astype("float32") if chunks else np.zeros((0, 0), dtype="float32")


def compare_ner(models=("spacy_sm", "distilbert_ner", "bert_base_ner"), device=None, labelled=LABELLED):
    """Location extraction on the 100 human-labelled HumAID tweets: every model
    scored with the Week 3 rule (exact / partial / incorrect / missing)."""
    import pandas as pd

    import week3_evaluation as w3e
    df = pd.read_csv(labelled, dtype=str).fillna("")
    texts, rows = df["text"].tolist(), []
    for key in models:
        try:
            runner = Runner(key, device=device)
        except Exception as exc:  # noqa: BLE001 - weights not downloadable / offline
            rows.append({"model": key, "hf_name": MODELS[key]["name"], "status": f"unavailable: {exc!r}"[:160]})
            continue
        t0 = time.perf_counter()
        preds = runner.locations(texts)
        seconds = time.perf_counter() - t0
        labels = [w3e.score_extraction(exp, p[0] if p else "") for exp, p in zip(df["expected_location"], preds)]
        n = len(labels)
        rows.append({"model": key, "hf_name": MODELS[key]["name"], "params_millions": MODELS[key]["params_m"],
                     "status": "ok", "device": runner.device, "n": n,
                     **{f"{k}_pct": round(100 * labels.count(k) / n, 1) for k in ("exact", "partial", "incorrect",
                                                                                    "missing")},
                     "extracted_any_pct": round(100 * sum(bool(p) for p in preds) / n, 1),
                     "load_seconds": runner.load_seconds, "inference_seconds": round(seconds, 3),
                     "tweets_per_second": round(n / seconds, 1)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", choices=["ner", "embed", "compare"])
    ap.add_argument("--model")
    ap.add_argument("--device", default=None, choices=dev.CHOICES)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=1, help="spaCy processes")
    ap.add_argument("--input", default=str(DEFAULT_INPUT))
    ap.add_argument("--output")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)

    if a.task == "compare":
        with tracking.track("ner_model_comparison", datasets=[LABELLED], split="100 labelled HumAID tweets") as run:
            rows = compare_ner(device=a.device)
            run["results"] = rows
            run["limitations"] = ["100 tweets from 2016-2018 events; scores are location extraction only"]
        out = Path(a.output or paths.EVALUATION / "ner_model_comparison.csv")
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "model", k))
        paths.atomic_write_text(out, "\n".join([",".join(fields)] + [
            ",".join(str(r.get(f, "")) for f in fields) for r in rows]) + "\n")
        print(json.dumps(rows, indent=2))
        return 0

    model = a.model or ("minilm" if a.task == "embed" else "spacy_sm")
    posts = read_posts(a.input, a.limit)
    ids, texts = [p[0] for p in posts], [p[1] for p in posts]
    with tracking.track(f"nlp_{a.task}", config={"model": model, "batch_size": a.batch_size, "device": a.device},
                        datasets=[a.input], model=MODELS[model]["name"]) as run:
        runner = Runner(model, a.device, a.batch_size, a.workers)
        t0 = time.perf_counter()
        if a.task == "ner":
            out = Path(a.output or paths.PROCESSED / f"nlp_ner_{model}.jsonl")
            paths.atomic_write_jsonl(out, [{"post_id": i, "locations": locs, "model": MODELS[model]["name"]}
                                           for i, locs in zip(ids, runner.locations(texts))])
        else:
            import numpy as np
            out = Path(a.output or paths.PROCESSED / f"embeddings_{model}.npz")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=np.array(ids), vectors=runner.embed(texts))
            tmp.replace(out)
        seconds = time.perf_counter() - t0
        run["results"] = {"records": len(ids), "device": runner.device, "load_seconds": runner.load_seconds,
                          "inference_seconds": round(seconds, 3),
                          "records_per_second": round(len(ids) / seconds, 1) if seconds else None,
                          "accelerator_memory_mb": dev.gpu_memory_mb(runner.device), "output": str(out)}
    print(json.dumps(run["results"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
