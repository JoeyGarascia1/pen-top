#!/usr/bin/env python3
"""
Build the decoder's language model. Replaces build_lexicon.py and build_bigrams.py.

  models/lexicon-50k.json  word list with log-frequencies (same format as before). Contractions that the subtitle
                           corpus splits ("don 't") are put back together.
  models/charlm.json       character n-gram (Witten-Bell), 8-bit steps, stored as one text string.

  python3 ml/build_lm.py                      # PenPal train text only (MIT)
  python3 ml/build_lm.py --iam                # also ml/data/english_sentences.txt (IAM text: check its licence)
  python3 ml/build_lm.py --corpus my.txt      # also any plain-text file, one sentence per line

--exclude FILE...: lines that must never be learned. A corpus line is dropped if it shares any 4-word run with one,
or is itself listed. Always pass evaluation text here.
"""
import argparse, collections, html, json, math, re
from pathlib import Path

from model import normalize_target_text

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data"
SYM = " abcdefghijklmnopqrstuvwxyz0123456789'"
SAFE = "".join(chr(c) for c in range(33, 127) if chr(c) not in '"\\')  # 92 characters JSON never escapes
END = SAFE[76]
STEP = 0.1  # nats per step

NT = dict(don="don't", didn="didn't", isn="isn't", doesn="doesn't", wasn="wasn't", couldn="couldn't", wouldn="wouldn't",
          shouldn="shouldn't", hasn="hasn't", haven="haven't", hadn="hadn't", aren="aren't", weren="weren't", ain="ain't",
          mustn="mustn't", needn="needn't")
# How the split-off endings divide between words (rough estimates; only the order of magnitude matters)
ENDINGS = {
    "'m": {"i'm": 1.0},
    "'s": {"it's": .24, "that's": .18, "what's": .09, "he's": .11, "she's": .055, "let's": .055, "there's": .06, "who's": .022,
           "here's": .022, "where's": .016, "how's": .008, "everything's": .003, "one's": .002, "today's": .001},
    "'re": {"you're": .56, "we're": .24, "they're": .17},
    "'ll": {"i'll": .48, "you'll": .16, "we'll": .15, "he'll": .06, "she'll": .03, "it'll": .04, "they'll": .05, "that'll": .02},
    "'ve": {"i've": .5, "you've": .24, "we've": .17, "they've": .06},
    "'d": {"i'd": .42, "you'd": .18, "he'd": .12, "she'd": .07, "we'd": .07, "they'd": .05},
}
JUNK = {"ll", "re", "ve", "quot", "amp", "lt", "gt", "nbsp", "http", "www", "com", "dont", "didnt", "im", "ive", "youre", "cant", "thats", "whats"}


def load_lexicon():
    raw = {}
    for ln in (DATA / "en_50k.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        p = ln.split()
        if len(p) == 2 and p[1].isdigit():
            raw.setdefault(p[0].lower(), int(p[1]))
    F = {w: c for w, c in raw.items() if re.fullmatch("[a-z]+", w) and (len(w) > 1 or w in "ai") and w not in JUNK}
    used = 0
    for a, b in NT.items():
        F[b] = raw.get(a, 0)
        used += F[b]
        F.pop(a, None)
    F["won't"] = int(raw["won"] * .88)
    F["won"] = raw["won"] - F["won't"]
    F["can't"] = max(1, raw["'t"] - used - F["won't"])
    F["can"] = max(1, raw["can"] - F["can't"])
    for end, d in ENDINGS.items():
        for w, share in d.items():
            F[w] = int(raw.get(end, 0) * share)
    return {w: c for w, c in F.items() if c > 0}


def norm(s):
    return normalize_target_text(html.unescape(s).replace('"', " "))


def runs(s, n=4):
    w = s.split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def build_ngram(lines, order, min_top):
    C = collections.defaultdict(collections.Counter)
    for ln in lines:
        t = " " + ln + " "
        for i in range(1, len(t)):
            for n in range(min(order, i + 1)):
                C[t[i - n:i]][t[i]] += 1
    S = {h: (sum(d.values()), len(d)) for h, d in C.items()}
    memo = {}

    def p(h, c):
        k = (h, c)
        if k not in memo:
            low = p(h[1:], c) if h else 1.0 / len(SYM)
            memo[k] = (C[h].get(c, 0) + S[h][1] * low) / (S[h][0] + S[h][1]) if h in S else low
        return memo[k]

    keep = {h: {c: p(h, c) for c, k in d.items() if len(h) < order - 1 or k >= min_top} for h, d in C.items()}
    keep = {h: d for h, d in keep.items() if d}
    bow = {}
    for h, d in keep.items():  # leftover probability mass goes to the shorter context
        low = sum(p(h[1:], c) for c in d) if h else len(d) / len(SYM)
        bow[h] = max(1e-4, 1 - sum(d.values())) / max(1e-4, 1 - low)
    return keep, bow


def q(x):
    return SAFE[min(91, max(0, round(-math.log(x) / STEP)))]


def pack(keep, bow):
    """Depth-first trie. Entry = symbol, probability; if the string is also a context: symbol+38, probability, back-off,
    its continuations, END."""
    out = []

    def walk(h):
        for c in sorted(keep[h], key=SYM.index):
            g, i = h + c, SYM.index(c)
            if g in keep:
                out.append(SAFE[i + 38] + q(keep[h][c]) + q(bow[g]))
                walk(g)
                out.append(END)
            else:
                out.append(SAFE[i] + q(keep[h][c]))
    walk("")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--min-top", type=int, default=2, help="drop longest-context entries seen fewer times than this")
    ap.add_argument("--iam", action="store_true")
    ap.add_argument("--corpus", nargs="*", default=[])
    ap.add_argument("--penpal-txt", help="PenPal training lines as text (otherwise read from penpal_prepared.pt)")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--exclude-held-out", action="store_true",
                    help="also exclude every held-out BRUSH and PenPal text (dev and test writers), without showing it")
    ap.add_argument("--out", default=str(ROOT / "models"))
    a = ap.parse_args()
    out = Path(a.out)

    F = load_lexicon()
    tot = sum(F.values())
    ws = sorted(F, key=lambda w: (-F[w], w))
    lex = {"count": len(ws), "words": ws, "logp100": [round(math.log(F[w] / tot) * 100) for w in ws]}
    (out / "lexicon-50k.json").write_text(json.dumps(lex, separators=(",", ":")), encoding="utf-8")

    if a.penpal_txt:
        lines = Path(a.penpal_txt).read_text().splitlines()
    else:
        import torch
        lines = [t for _, t, _ in torch.load(DATA / "penpal_prepared.pt", weights_only=False)["train"]]
    if a.iam:
        lines += (DATA / "english_sentences.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
    for f in a.corpus:
        lines += Path(f).read_text(encoding="utf-8", errors="ignore").splitlines()
    lines = [norm(x) for x in lines]
    ex = [norm(x) for f in a.exclude for x in Path(f).read_text(encoding="utf-8", errors="ignore").splitlines()]
    if a.exclude_held_out:
        import torch
        for f, k in (("v2_dataset.pt", "val_phrases"), ("penpal_prepared.pt", "val")):
            ex += [norm(t) for _, t, _ in torch.load(DATA / f, weights_only=False)[k]]
    ex_full, ex_runs = set(ex), set().union(*(runs(x) for x in ex)) if ex else set()
    kept = [x for x in lines if x and x not in ex_full and not (runs(x) & ex_runs)]
    print(f"text: {len(kept)} lines, {sum(len(x.split()) for x in kept)} words ({len(lines) - len(kept)} lines excluded or empty)")

    keep, bow = build_ngram(kept, a.order, a.min_top)
    s = pack(keep, bow)
    lm = {"order": a.order, "symbols": SYM, "step": STEP, "entries": sum(map(len, keep.values())), "trie": s}
    if (out / "charlm.json").exists():  # keep the tuned settings; run ml/tune_decoder.mjs again afterwards
        lm["decoder"] = json.loads((out / "charlm.json").read_text()).get("decoder", {})
    (out / "charlm.json").write_text(json.dumps(lm, separators=(",", ":")), encoding="utf-8")
    for f in ("lexicon-50k.json", "charlm.json"):
        print(f"{f}: {(out / f).stat().st_size / 1024:.0f} KB")
    print("entries", lm["entries"])


if __name__ == "__main__":
    main()
