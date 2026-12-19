"""
Entity-level scorer for Hindi NER JSON outputs.

Matching rules (state these in the report):
  1. Output parsing: take the model output string, extract the first {...} JSON object.
     It is VALID only if it is a dict with key "entities" whose value is a list of
     dicts, each with a string "text" and a "type" in {PER, ORG, LOC}.
  2. Invalid outputs count as ZERO predicted entities, so every gold entity in that
     sentence becomes a false negative. The invalid rate is reported separately.
  3. Text normalisation (applied to gold and predicted text): Unicode NFC,
     strip, collapse internal whitespace to one space. Nothing else
     (no lower-casing, no punctuation stripping). This is the PRIMARY ("strict") score.
     Secondary score (punct=True): additionally removes spaces before . , ) and after (
     so "पी . कुलकर्णी" == "पी. कुलकर्णी". Applied identically to gold and predictions.
  4. A prediction matches a gold entity iff normalised text AND type are equal.
  5. Duplicates: entities are compared per sentence as multisets.
     TP = sum over (text, type) of min(gold_count, pred_count).
     So predicting the same entity twice when gold has it once = 1 TP + 1 FP.
  6. Scores are micro-averaged over the whole test set, per type and overall.
"""

import json
import random
import re
import unicodedata
from collections import Counter

TYPES = ("PER", "ORG", "LOC")


def normalise(text: str, punct: bool = False) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    if punct:
        text = re.sub(r"\s+([.,)])", r"\1", text)
        text = re.sub(r"\(\s+", "(", text)
    return text


def _extract_json(s: str):
    """Return parsed object from the first {...} block in s, or None."""
    if not isinstance(s, str):
        return None
    start = s.find("{")
    if start == -1:
        return None
    # scan for the matching closing brace
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(s[start : i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def parse_output(s: str, punct: bool = False):
    """Return (entities_list, is_valid). entities_list = [(text, type), ...]."""
    obj = _extract_json(s)
    if not isinstance(obj, dict) or not isinstance(obj.get("entities"), list):
        return [], False
    ents = []
    for e in obj["entities"]:
        if (
            not isinstance(e, dict)
            or not isinstance(e.get("text"), str)
            or e.get("type") not in TYPES
        ):
            return [], False
        ents.append((normalise(e["text"], punct), e["type"]))
    return ents, True


def gold_entities(gold_json, punct: bool = False):
    """gold_json: dict like {"entities": [...]} or a JSON string of it."""
    if isinstance(gold_json, str):
        gold_json = json.loads(gold_json)
    return [(normalise(e["text"], punct), e["type"]) for e in gold_json["entities"]]


def sentence_counts(gold, pred):
    """Per-type (tp, fp, fn) for one sentence."""
    g, p = Counter(gold), Counter(pred)
    out = {t: [0, 0, 0] for t in TYPES}
    for key in set(g) | set(p):
        t = key[1]
        tp = min(g[key], p[key])
        out[t][0] += tp
        out[t][1] += p[key] - tp
        out[t][2] += g[key] - tp
    return out


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def aggregate(per_sentence):
    tot = {t: [0, 0, 0] for t in TYPES}
    for c in per_sentence:
        for t in TYPES:
            for k in range(3):
                tot[t][k] += c[t][k]
    res = {}
    for t in TYPES:
        p, r, f = _prf(*tot[t])
        res[t] = {"precision": p, "recall": r, "f1": f,
                  "tp": tot[t][0], "fp": tot[t][1], "fn": tot[t][2]}
    all_c = [sum(tot[t][k] for t in TYPES) for k in range(3)]
    p, r, f = _prf(*all_c)
    res["overall"] = {"precision": p, "recall": r, "f1": f,
                      "tp": all_c[0], "fp": all_c[1], "fn": all_c[2]}
    return res


def score(gold_list, pred_strings, punct: bool = False):
    """gold_list: list of gold dicts/JSON strings; pred_strings: raw model outputs.
    Returns (results_dict, per_sentence_counts). Invalid outputs count as no entities."""
    assert len(gold_list) == len(pred_strings), "length mismatch"
    per_sent, n_invalid = [], 0
    for g, s in zip(gold_list, pred_strings):
        pred, ok = parse_output(s, punct)
        n_invalid += not ok
        per_sent.append(sentence_counts(gold_entities(g, punct), pred))
    res = aggregate(per_sent)
    res["invalid_json_rate"] = n_invalid / len(pred_strings)
    res["n_invalid"] = n_invalid
    res["n"] = len(pred_strings)
    return res, per_sent


def bootstrap_ci(per_sent, n_boot=1000, seed=0, alpha=0.05):
    """95% bootstrap CI (resampling sentences) for each type's F1 and overall F1."""
    rng = random.Random(seed)
    n = len(per_sent)
    keys = list(TYPES) + ["overall"]
    samples = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        r = aggregate([per_sent[i] for i in idx])
        for k in keys:
            samples[k].append(r[k]["f1"])
    ci = {}
    for k in keys:
        v = sorted(samples[k])
        ci[k] = (v[int(alpha / 2 * n_boot)], v[int((1 - alpha / 2) * n_boot) - 1])
    return ci


def paired_bootstrap(per_sent_a, per_sent_b, n_boot=1000, seed=0):
    """Share of bootstrap samples where model B's overall F1 > model A's (same sentences)."""
    rng = random.Random(seed)
    n = len(per_sent_a)
    wins = 0
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        fa = aggregate([per_sent_a[i] for i in idx])["overall"]["f1"]
        fb = aggregate([per_sent_b[i] for i in idx])["overall"]["f1"]
        wins += fb > fa
    return wins / n_boot


def print_table(res, ci=None, name="model"):
    print(f"\n== {name} ==  invalid JSON: {res['n_invalid']}/{res['n']} "
          f"({res['invalid_json_rate']:.1%})")
    print(f"{'type':8} {'P':>7} {'R':>7} {'F1':>7}   95% CI (F1)")
    for k in list(TYPES) + ["overall"]:
        r = res[k]
        c = f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]" if ci else ""
        print(f"{k:8} {r['precision']:7.3f} {r['recall']:7.3f} {r['f1']:7.3f}   {c}")
