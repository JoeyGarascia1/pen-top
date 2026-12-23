#!/usr/bin/env python3
"""
Build a compact, clean English word-frequency lexicon (top 50,000 alphabetic
words + log-probabilities) for CTC prefix beam search in both Python and browser JS.
Output: ../models/lexicon-50k.json (~550 KB)
"""
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FREQ_IN = ROOT / "ml" / "data" / "en_50k.txt"
LEX_OUT = ROOT / "models" / "lexicon-50k.json"


def main():
    words = []
    seen = set()
    total_count = 0

    for line in FREQ_IN.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        w = parts[0].lower()
        # Keep clean alphabetic words + common single-letter words ('a', 'i')
        if not re.fullmatch(r"[a-z]+", w):
            continue
        if len(w) == 1 and w not in ("a", "i"):
            continue
        if w in seen:
            continue
        try:
            cnt = int(parts[1])
        except ValueError:
            continue
        if cnt <= 0:
            continue
        seen.add(w)
        words.append((w, cnt))
        total_count += cnt
        if len(words) >= 50000:
            break

    # Store compactly as parallel arrays or list of [word, negLog10ProbScaled]
    # Even smaller: sorted by frequency rank, store words array + int log-prob * 100
    payload = {
        "count": len(words),
        "words": [w for w, _ in words],
        "logp100": [int(round(math.log(cnt / total_count) * 100)) for _, cnt in words],
    }
    LEX_OUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(words)} words to {LEX_OUT} ({LEX_OUT.stat().st_size / 1024:.1f} KB)")
    print("Top 15 words:", words[:15])


if __name__ == "__main__":
    main()
