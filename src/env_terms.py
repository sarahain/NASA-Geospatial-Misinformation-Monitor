"""Rule-based environmental term recognition and claim-relevance classification.

All vocabulary comes from ``config/environmental_terms.yaml`` (editable). The
output is deliberately *descriptive*: it says which hazard categories are
mentioned, how (term / hashtag / misspelling / abbreviation), and whether the
wording is negated, a question, a rumour, hedged or figurative. A post that
merely mentions a river or a fire is **not** automatically a verifiable claim:
``claim_relevance`` is ``verifiable_claim`` only when an asserted (not
negated / questioned / hypothetical / figurative) hazard mention is present.

The existing ``relevance_filter`` (Week 5) and the LLM annotations remain the
primary classifiers; this module adds an independent, transparent layer that
can be combined with them (see ``combine_with_existing``).
"""
import re
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TERMS_PATH = ROOT / "config" / "environmental_terms.yaml"
VERSION = "env_terms-1.0"

RELEVANCE_LABELS = ("verifiable_claim", "unverifiable_mention", "negated_or_denial", "question_or_rumor",
                    "hypothetical_or_forecast", "figurative", "not_environmental")


def _phrase_re(phrase):
    p = re.escape(phrase.lower()).replace(r"\ ", r"[\s\-]+")
    left = r"(?<![\w])" if phrase[:1].isalnum() else ""
    right = r"(?![\w])" if phrase[-1:].isalnum() else ""
    return re.compile(left + p + right)


@lru_cache(maxsize=4)
def load_config(path=str(TERMS_PATH)):
    cfg = yaml.safe_load(Path(path).read_text())
    compiled = {}
    for cat, spec in cfg["categories"].items():
        entries = []
        for kind in ("terms", "misspellings", "abbreviations"):
            for t in spec.get(kind) or []:
                entries.append((kind, str(t), _phrase_re(str(t))))
        tags = [str(h).lower() for h in spec.get("hashtags") or []]
        compiled[cat] = {"entries": entries, "hashtags": tags, "verifiable_with": spec.get("verifiable_with", [])}
    cues = {k: [(str(c), _phrase_re(str(c))) for c in v] for k, v in cfg.get("cues", {}).items()}
    aliases = {str(k).lower(): v for k, v in (cfg.get("regional_aliases") or {}).items()}
    return {"version": cfg.get("version"), "categories": compiled, "cues": cues, "aliases": aliases}


HASHTAG_RE = re.compile(r"#(\w+)")


def _cue_hits(cues, low):
    return [c for c, rx in cues if rx.search(low)]


def extract_terms(text, config=None):
    """Return {category: [ {term, kind, span} ]} for every match in ``text``."""
    cfg = config or load_config()
    low = (text or "").lower()
    tags = [t.lower() for t in HASHTAG_RE.findall(low)]
    found = {}
    for cat, spec in cfg["categories"].items():
        hits, seen = [], set()
        for kind, term, rx in spec["entries"]:
            for m in rx.finditer(low):
                if kind == "abbreviations" and not re.search(r"(?<![\w])" + re.escape(term) + r"(?![\w])", text or ""):
                    continue   # abbreviations must keep their capitalisation (AQI, not "aqi" inside a word)
                key = (m.start(), m.end())
                if key not in seen:
                    seen.add(key)
                    hits.append({"term": term, "kind": kind, "span": key})
        for tag in tags:
            for h in spec["hashtags"]:
                if tag == h or (len(h) >= 5 and h in tag):
                    hits.append({"term": "#" + tag, "kind": "hashtag", "span": None})
                    break
        if hits:
            # Drop matches fully contained in a longer match of the same category.
            spans = [h["span"] for h in hits if h["span"]]
            hits = [h for h in hits if not h["span"] or not any(
                s != h["span"] and s[0] <= h["span"][0] and h["span"][1] <= s[1] for s in spans)]
            found[cat] = hits
    return found


def linguistic_cues(text, config=None):
    cfg = config or load_config()
    low = (text or "").lower()
    out = {k: _cue_hits(v, low) for k, v in cfg["cues"].items()}
    out["question"] = out.get("question", []) + (["?"] if "?" in low and "?" not in out.get("question", []) else [])
    return out


def expand_regional_aliases(text, config=None):
    """Return canonical place names for regional expressions found in ``text``."""
    cfg = config or load_config()
    low = (text or "").lower()
    return [canon for alias, canon in cfg["aliases"].items() if _phrase_re(alias).search(low)]


PRIORITY = ["wildfire", "flood", "drought", "air_quality", "severe_weather", "land_change", "hydrology"]


def primary_category(terms):
    if not terms:
        return None
    return max(terms, key=lambda c: (len(terms[c]), -PRIORITY.index(c) if c in PRIORITY else -99))


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
NEGATION_WINDOW = 40   # characters before a hazard term in which a negation applies


def _sentence_reading(sentence, terms, cfg):
    """How one sentence that contains hazard terms should be read. Cues are
    scoped to the sentence (and negations to the words just before a hazard
    term) so a stray "if" or "not" elsewhere in a long post does not discard it."""
    low = sentence.lower()
    cues = cfg["cues"]
    spans = [h["span"] for hits in terms.values() for h in hits if h["span"]]
    neg = [c for c, rx in cues.get("negation", []) for m in rx.finditer(low)
           if any(0 <= start - m.end() <= NEGATION_WINDOW for start, _ in spans)]
    neg += _cue_hits(cues.get("strong_denial", []), low)
    if neg:
        return "negated_or_denial", sorted(set(neg))
    q = [c for c, rx in cues.get("question", []) if c != "?" and rx.search(low)]
    if low.rstrip().endswith("?") or (q and low.lstrip().startswith(tuple(q))):
        return "question_or_rumor", q or ["?"]
    if _cue_hits(cues.get("assertive", []), low):
        return "asserted", []
    hedge = _cue_hits(cues.get("hedge", []), low)
    if hedge:
        return "hypothetical_or_forecast", hedge
    return "asserted", []


def classify(text, config=None):
    """Transparent claim-relevance classification for one post."""
    cfg = config or load_config()
    terms = extract_terms(text, cfg)
    cues = linguistic_cues(text, cfg)
    cats = sorted(terms)
    primary = primary_category(terms)
    hazard_mentions = sum(len(v) for v in terms.values())
    figurative_only = bool(cues.get("figurative")) and hazard_mentions <= len(cues["figurative"])

    readings = []
    for sent in SENTENCE_RE.split(text or ""):
        st = extract_terms(sent, cfg)
        if st:
            readings.append(_sentence_reading(sent, st, cfg))
    if not readings and terms:          # hashtag-only match etc.
        readings = [("asserted", [])]
    asserted = any(r == "asserted" for r, _ in readings)
    cues["scoped"] = [r for r, _ in readings]

    def _first(label):
        return next((c for r, c in readings if r == label), [])

    if not terms:
        label, reason = "not_environmental", "no environmental term from config/environmental_terms.yaml"
    elif figurative_only:
        label, reason = "figurative", f"figurative use: {cues['figurative'][:3]}"
    elif cues.get("rumor"):
        label, reason = "question_or_rumor", f"rumour cue: {cues['rumor'][:3]}"
    elif not asserted:
        label = next(lab for lab in ("negated_or_denial", "question_or_rumor", "hypothetical_or_forecast")
                     if any(r == lab for r, _ in readings))
        reason = f"{label.replace('_', ' ')} in every hazard sentence: {_first(label)[:3]}"
    elif primary in ("hydrology", "land_change") and not ({"flood", "drought", "wildfire"} & set(cats)) and \
            not (cues.get("rising") or cues.get("falling")):
        label, reason = "unverifiable_mention", f"mentions {primary} without an asserted change or event"
    else:
        n = sum(r == "asserted" for r, _ in readings)
        label, reason = "verifiable_claim", f"asserted {primary} event ({n} asserted sentence(s), {hazard_mentions} term match(es))"

    direction = None
    if cues.get("rising") and not cues.get("falling"):
        direction = "rising"
    elif cues.get("falling") and not cues.get("rising"):
        direction = "falling"
    return {"categories": cats, "primary_category": primary, "terms": terms, "cues": cues,
            "claim_relevance": label, "reason": reason, "water_direction": direction,
            "regional_places": expand_regional_aliases(text, cfg), "classifier_version": VERSION,
            "terms_version": cfg.get("version")}


LLM_TO_CATEGORY = {"wildfire": "wildfire", "flood": "flood", "hurricane": "severe_weather", "typhoon": "severe_weather",
                   "tornado": "severe_weather", "severe_weather": "severe_weather", "mudslide": "land_change",
                   "drought": "drought", "earthquake": None, "other": None, "none": None}


def combine_with_existing(text, llm_hazard_type=None, llm_stance=None, relevance=None):
    """Merge this rule layer with the existing LLM annotation and Week 5
    relevance-filter output without overwriting either. The final category
    prefers agreement; disagreements are recorded, not hidden."""
    rule = classify(text)
    llm_cat = LLM_TO_CATEGORY.get(str(llm_hazard_type or "").lower())
    agree = llm_cat is not None and llm_cat in rule["categories"]
    water = {"flood", "drought", "hydrology"}
    compatible = llm_cat in water and bool(water & set(rule["categories"]))
    category = llm_cat if (agree or compatible) else (rule["primary_category"] or llm_cat)
    relevance_label = rule["claim_relevance"]
    if llm_stance == "denies_event" and relevance_label == "verifiable_claim":
        relevance_label = "negated_or_denial"
    return {**rule, "final_category": category, "llm_category": llm_cat, "rule_llm_agree": agree,
            "final_relevance": relevance_label,
            "relevance_filter_label": (relevance or {}).get("relevance_label")}
