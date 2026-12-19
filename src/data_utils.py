"""
Data helpers shared by all notebooks: loading naamapadam (hi), BIO -> JSON,
sentence keys for duplicate / overlap detection, and the label-noise probes.
"""
import re
import unicodedata

LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]  # order from naamapadam.py

# naamapadam ships only a loading script (unsupported by datasets>=4), so we read
# Hugging Face's auto-converted Parquet branch of the same data.
PARQUET_BASE = "hf://datasets/ai4bharat/naamapadam@refs%2Fconvert%2Fparquet/hi"

# Hindi postpositions / function words that should never start or end an entity
POSTPOS = {"में", "के", "की", "का", "को", "से", "ने", "पर", "तक", "द्वारा", "लिए",
           "है", "हैं", "था", "थे", "और", "तथा", "एवं", "या"}
# Function words that, inside a long (>=6 token) span, signal an alignment overrun
INTERNAL_BAD = {"में", "के", "की", "का", "को", "से", "ने", "पर", "द्वारा", "है", "हैं", "था", "थे"}
BRACKETS = {"(", ")", "[", "]", "{", "}"}
HONORIFICS = {"श्री", "श्रीमती", "सुश्री", "डॉ", "डॉ.", "डा.", "प्रो.", "प्रोफेसर", "श्रीमान", "जी", "साहब"}
PUNCT_TOKEN = re.compile(r"^[\W_\d०-९]+$")      # punctuation or digits (analysis probe)
PUNCT_ONLY = re.compile(r"^[^\w\s]+$")           # punctuation only (filter rule)
LATIN = re.compile(r"[A-Za-z]")


def load_naamapadam():
    """Return a DatasetDict with train / validation / test (tokens, ner_tags as ints)."""
    from datasets import load_dataset
    files = {s: f"{PARQUET_BASE}/{s}/*.parquet" for s in ["train", "validation", "test"]}
    return load_dataset("parquet", data_files=files)


def to_tags(ids):
    return [LABELS[i] for i in ids]


def bio_problems(tags):
    """Names of BIO violations in one sequence ('I_after_O', 'I_type_switch')."""
    probs, prev = [], "O"
    for t in tags:
        if t.startswith("I-"):
            if prev == "O":
                probs.append("I_after_O")
            elif prev[2:] != t[2:]:
                probs.append("I_type_switch")
        prev = t
    return probs


def bio_to_entities(tokens, tags):
    """Lenient BIO -> {"entities": [...]}. An I- tag that cannot continue the current
    entity (after O, or of a different type) starts a new entity. Entity text is the
    tokens joined by single spaces, i.e. exactly as the sentence is shown to the model."""
    ents, cur, cur_type = [], [], None
    for tok, tag in zip(tokens, tags):
        if tag == "O":
            if cur:
                ents.append({"text": " ".join(cur), "type": cur_type})
            cur, cur_type = [], None
        elif tag.startswith("B-") or tag[2:] != cur_type:
            if cur:
                ents.append({"text": " ".join(cur), "type": cur_type})
            cur, cur_type = [tok], tag[2:]
        else:
            cur.append(tok)
    if cur:
        ents.append({"text": " ".join(cur), "type": cur_type})
    return {"entities": ents}


def norm_key(s):
    """Exact duplicate key: NFC + collapsed whitespace."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip()


def loose_key(s):
    """Near-duplicate key: also drops punctuation (incl. । ॥) and digits."""
    s = norm_key(s)
    s = re.sub(r"[\u0964\u0965.,;:!?\"'()\[\]{}\-–—0-9०-९]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def probe(target, tags):
    """Heuristic flags for suspicious machine labels (used for analysis, not as filters)."""
    flags = set()
    for e in target["entities"]:
        toks = e["text"].split()
        if toks[-1] in POSTPOS or toks[0] in POSTPOS:
            flags.add("postposition_in_span")
        if toks[0] in HONORIFICS or toks[-1] in HONORIFICS:
            flags.add("honorific_in_span")
        if len(toks) >= 6:
            flags.add("very_long_span(>=6)")
        if any(PUNCT_TOKEN.match(t) for t in toks):
            flags.add("punct_or_digit_in_span")
        if LATIN.search(e["text"]):
            flags.add("latin_in_span")
    if bio_problems(tags):
        flags.add("broken_BIO")
    return flags


def bad_boundary(target):
    """Rule R3: an entity starts/ends with a postposition or punctuation token, or contains a bracket."""
    for e in target["entities"]:
        toks = e["text"].split()
        if toks[0] in POSTPOS or toks[-1] in POSTPOS:
            return True
        if PUNCT_ONLY.match(toks[0]) or PUNCT_ONLY.match(toks[-1]):
            return True
        if any(t in BRACKETS for t in toks):
            return True
    return False


def long_overrun(target, min_len=6):
    """Rule R4: a long span (>= min_len tokens) that contains a function word inside it."""
    for e in target["entities"]:
        toks = e["text"].split()
        if len(toks) >= min_len and any(t in INTERNAL_BAD for t in toks[1:-1]):
            return True
    return False
