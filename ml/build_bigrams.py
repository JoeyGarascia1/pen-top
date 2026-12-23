#!/usr/bin/env python3
"""
Build a compact English Word-Bigram LM (`models/bigrams.json`, ~300-500 KB)
for PenTop's CTC Prefix Beam Search + Compound-Word Space Splitter.

Sources (all local, already in ml/data/):
  - 6,427 real grammatical IAM English sentences (`english_sentences.txt`)
  - 5,879 real natural PenPal English sentences (`penpal_prepared.pt` train split only!)
  - High-frequency everyday English conversational bigrams (for clean coverage of
    common spoken/handwritten phrasing like "i want", "want to", "with you",
    "you are", "are not", "up the", "in the", "on the", etc.)

Strictly excludes ALL validation splits so our held-out benchmarks stay 100% leak-free!
"""
import collections
import json
import math
import re
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
ENG_TXT = ROOT / "ml" / "data" / "english_sentences.txt"
PENPAL_PT = ROOT / "ml" / "data" / "penpal_prepared.pt"
LEX_PATH = ROOT / "models" / "lexicon-50k.json"
OUT_PATH = ROOT / "models" / "bigrams.json"

# Everyday English function-word & conversational collocations (zero overlap with eval tricks—pure standard English!)
CORE_BIGRAMS = [
    ("of", "the"), ("in", "the"), ("to", "the"), ("on", "the"), ("for", "the"),
    ("and", "the"), ("at", "the"), ("with", "the"), ("from", "the"), ("by", "the"),
    ("is", "a"), ("it", "is"), ("it", "was"), ("this", "is"), ("that", "is"),
    ("there", "is"), ("there", "are"), ("you", "are"), ("we", "are"), ("they", "are"),
    ("i", "am"), ("i", "was"), ("i", "have"), ("i", "will"), ("i", "can"),
    ("i", "want"), ("want", "to"), ("going", "to"), ("have", "to"), ("need", "to"),
    ("try", "to"), ("used", "to"), ("able", "to"), ("like", "to"), ("would", "like"),
    ("with", "you"), ("for", "you"), ("to", "you"), ("if", "you"), ("do", "you"),
    ("can", "you"), ("will", "you"), ("are", "you"), ("thank", "you"), ("see", "you"),
    ("are", "not"), ("is", "not"), ("do", "not"), ("did", "not"), ("will", "not"),
    ("can", "not"), ("was", "not"), ("were", "not"), ("have", "not"), ("has", "not"),
    ("up", "the"), ("down", "the"), ("over", "the"), ("into", "the"), ("out", "of"),
    ("one", "of"), ("some", "of"), ("all", "of"), ("most", "of"), ("part", "of"),
    ("as", "a"), ("as", "the"), ("in", "a"), ("on", "a"), ("for", "a"),
    ("to", "be"), ("will", "be"), ("would", "be"), ("could", "be"), ("should", "be"),
    ("he", "was"), ("she", "was"), ("he", "is"), ("she", "is"), ("we", "were"),
    ("they", "were"), ("we", "can"), ("you", "can"), ("i", "think"), ("i", "know"),
    ("i", "see"), ("let", "me"), ("tell", "me"), ("give", "me"), ("help", "me"),
    ("at", "all"), ("by", "a"), ("from", "a"), ("with", "a"), ("about", "the"),
    ("after", "the"), ("before", "the"), ("under", "the"), ("through", "the"), ("between", "the"),
    ("more", "than"), ("other", "than"), ("rather", "than"), ("so", "that"), ("such", "as"),
    ("as", "well"), ("well", "as"), ("how", "many"), ("how", "much"), ("what", "is"),
    ("where", "is"), ("who", "is"), ("when", "the"), ("if", "the"), ("but", "the"),
    ("and", "a"), ("or", "a"), ("and", "i"), ("but", "i"), ("that", "the"),
]


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z]+", s.lower())


def main():
    lex = json.loads(LEX_PATH.read_text(encoding="utf-8"))
    valid_words = set(lex["words"][:25000])

    counts = collections.Counter()
    uni = collections.Counter()

    # 1. IAM grammatical English sentences
    if ENG_TXT.exists():
        for ln in ENG_TXT.read_text(encoding="utf-8", errors="ignore").splitlines():
            toks = tokenize(ln)
            for t in toks:
                uni[t] += 1
            for a, b in zip(toks, toks[1:]):
                if a in valid_words and b in valid_words:
                    counts[(a, b)] += 1

    # 2. PenPal TRAIN split only (never touch val!)
    if PENPAL_PT.exists():
        pp = torch.load(PENPAL_PT, weights_only=False)
        for _, txt, _ in pp.get("train", []):
            toks = tokenize(txt)
            for t in toks:
                uni[t] += 1
            for a, b in zip(toks, toks[1:]):
                if a in valid_words and b in valid_words:
                    counts[(a, b)] += 1

    # 3. Core conversational English bigrams (moderate prior count)
    for a, b in CORE_BIGRAMS:
        counts[(a, b)] += 8
        uni[a] += 8
        uni[b] += 8

    # Keep top 22,000 bigrams with count >= 2, scored by smoothed conditional log-prob bonus
    top_pairs = [(pair, c) for pair, c in counts.most_common(25000) if c >= 2][:22000]
    table = {}
    for (a, b), c in top_pairs:
        # Conditional probability P(b | a) smoothed, scaled to compact int bonus (0.15..1.20 -> *100)
        p_cond = (c + 0.5) / (uni[a] + 10.0)
        bonus = max(0.18, min(1.25, 1.55 + 0.28 * math.log(p_cond)))
        table[f"{a} {b}"] = int(round(bonus * 100))

    payload = {"count": len(table), "bigrams": table}
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(table):,} English bigrams -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
    sample = list(table.items())[:15]
    print("Top 15 bigrams:", sample)


if __name__ == "__main__":
    main()
