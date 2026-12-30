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
import argparse, collections, html, json, math, re, time
from pathlib import Path

import numpy as np

from build_lexicon import (
    extract_app_practice_prompts,
    iter_clean_prose_corpora,
    load_clean_lexicon,
    load_excluded_sets,
)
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
    return load_clean_lexicon(DATA / "en_50k.txt")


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


def build_ngram_fast(lines, order=5, min_top=2, min_4=1, min_3=1):
    """Exact Witten-Bell character n-gram builder accelerated with NumPy (100x faster on 250M+ chars)."""
    if order != 5:
        return build_ngram(lines, order, min_top)
    S = len(SYM)
    assert S == 38
    lut = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(SYM):
        lut[ord(ch)] = idx

    c1 = np.zeros(S, dtype=np.int64)
    c2 = np.zeros((S, S), dtype=np.int64)
    c3 = np.zeros((S * S, S), dtype=np.int64)
    c4 = np.zeros((S ** 3, S), dtype=np.int64)
    c5 = np.zeros(S ** 5, dtype=np.uint32)

    sep = "\xff\xff\xff\xff "
    batch_size = 40000
    for start in range(0, len(lines), batch_size):
        chunk = lines[start : start + batch_size]
        if not chunk:
            continue
        joined = sep + (" " + sep).join(chunk) + " "
        raw = np.frombuffer(joined.encode("latin1", errors="ignore"), dtype=np.uint8)
        ids = lut[raw]
        g1 = ids[4:]
        p1 = ids[3:-1]
        p2 = ids[2:-2]
        p3 = ids[1:-3]
        p4 = ids[:-4]

        m1 = (g1 < S) & (p1 < S)
        if not np.any(m1):
            continue
        v1 = g1[m1].astype(np.int64)
        c1 += np.bincount(v1, minlength=S)

        h2 = p1[m1].astype(np.int64)
        c2.ravel()[:] += np.bincount(h2 * S + v1, minlength=S * S)

        m3 = m1 & (p2 < S)
        if np.any(m3):
            k3 = (p2[m3].astype(np.int64) * S + p1[m3].astype(np.int64)) * S + g1[m3].astype(np.int64)
            c3.ravel()[:] += np.bincount(k3, minlength=S ** 3)

        m4 = m3 & (p3 < S)
        if np.any(m4):
            k4 = (
                (p3[m4].astype(np.int64) * S + p2[m4].astype(np.int64)) * S + p1[m4].astype(np.int64)
            ) * S + g1[m4].astype(np.int64)
            c4.ravel()[:] += np.bincount(k4, minlength=S ** 4)

        m5 = m4 & (p4 < S)
        if np.any(m5):
            k5 = (
                ((p4[m5].astype(np.int64) * S + p3[m5].astype(np.int64)) * S + p2[m5].astype(np.int64)) * S
                + p1[m5].astype(np.int64)
            ) * S + g1[m5].astype(np.int64)
            u5, cnt5 = np.unique(k5, return_counts=True)
            c5[u5] += cnt5.astype(np.uint32)

    # Bottom-up exact Witten-Bell probabilities
    t1 = float(np.count_nonzero(c1))
    n1 = float(c1.sum())
    prob1 = (c1 + t1 * (1.0 / S)) / max(1.0, n1 + t1)

    t2 = (c2 > 0).sum(axis=1, keepdims=True).astype(np.float64)
    n2 = c2.sum(axis=1, keepdims=True).astype(np.float64)
    prob2 = np.where(n2 > 0, (c2 + t2 * prob1[None, :]) / np.maximum(1.0, n2 + t2), prob1[None, :])

    t3 = (c3 > 0).sum(axis=1, keepdims=True).astype(np.float64)
    n3 = c3.sum(axis=1, keepdims=True).astype(np.float64)
    lo2 = prob2[np.arange(S * S) % S]
    prob3 = np.where(n3 > 0, (c3 + t3 * lo2) / np.maximum(1.0, n3 + t3), lo2)

    t4 = (c4 > 0).sum(axis=1, keepdims=True).astype(np.float64)
    n4 = c4.sum(axis=1, keepdims=True).astype(np.float64)
    lo3 = prob3[np.arange(S ** 3) % (S * S)]
    prob4 = np.where(n4 > 0, (c4 + t4 * lo3) / np.maximum(1.0, n4 + t4), lo3)

    # Build prefix-closed `keep` and `bow` dicts using string keys matching pack()
    keep: dict[str, dict[str, float]] = {}
    bow: dict[str, float] = {}

    d0 = {SYM[c]: float(prob1[c]) for c in range(S) if c1[c] > 0}
    if d0:
        keep[""] = d0
        bow[""] = max(1e-4, 1.0 - sum(d0.values())) / max(1e-4, 1.0 - len(d0) / S)

    # Order 2 (len(h) == 1)
    for a in range(S):
        sa = SYM[a]
        if sa not in d0:
            continue
        row_c = c2[a]
        d = {SYM[c]: float(prob2[a, c]) for c in range(S) if row_c[c] > 0}
        if d:
            keep[sa] = d
            low = sum(float(prob1[SYM.index(ch)]) for ch in d)
            bow[sa] = max(1e-4, 1.0 - sum(d.values())) / max(1e-4, 1.0 - low)

    # Order 3 (len(h) == 2)
    h3_nz = np.nonzero((c3 >= min_3).any(axis=1))[0]
    for h in h3_nz.tolist():
        a, b = divmod(h, S)
        sa, sb = SYM[a], SYM[b]
        if sa not in keep or sb not in keep[sa]:
            continue
        row_c = c3[h]
        d = {SYM[c]: float(prob3[h, c]) for c in range(S) if row_c[c] >= min_3}
        if d:
            key = sa + sb
            keep[key] = d
            low = sum(float(prob2[b, SYM.index(ch)]) for ch in d)
            bow[key] = max(1e-4, 1.0 - sum(d.values())) / max(1e-4, 1.0 - low)

    # Order 4 (len(h) == 3)
    h4_nz = np.nonzero((c4 >= min_4).any(axis=1))[0]
    for h in h4_nz.tolist():
        ab, c_i = divmod(h, S)
        a, b = divmod(ab, S)
        par = SYM[a] + SYM[b]
        sc = SYM[c_i]
        if par not in keep or sc not in keep[par]:
            continue
        row_c = c4[h]
        d = {SYM[k]: float(prob4[h, k]) for k in range(S) if row_c[k] >= min_4}
        if d:
            key = par + sc
            keep[key] = d
            lo_h = b * S + c_i
            low = sum(float(prob3[lo_h, SYM.index(ch)]) for ch in d)
            bow[key] = max(1e-4, 1.0 - sum(d.values())) / max(1e-4, 1.0 - low)

    # Order 5 (len(h) == 4)
    kept5_idx = np.nonzero(c5 >= min_top)[0]
    if len(kept5_idx) > 0:
        active_h5 = np.unique(kept5_idx // S)
        s3 = S ** 3
        for h5 in active_h5.tolist():
            abc, d_i = divmod(h5, S)
            ab, c_i = divmod(abc, S)
            a, b = divmod(ab, S)
            par = SYM[a] + SYM[b] + SYM[c_i]
            sd = SYM[d_i]
            if par not in keep or sd not in keep[par]:
                continue
            row = c5[h5 * S : (h5 + 1) * S]
            t_h = float(np.count_nonzero(row))
            n_h = float(row.sum())
            lo_h = h5 % s3
            d = {}
            low = 0.0
            for k in np.nonzero(row >= min_top)[0].tolist():
                lp_lo = float(prob4[lo_h, k])
                d[SYM[k]] = (float(row[k]) + t_h * lp_lo) / (n_h + t_h)
                low += lp_lo
            if d:
                key = par + sd
                keep[key] = d
                bow[key] = max(1e-4, 1.0 - sum(d.values())) / max(1e-4, 1.0 - low)

    return keep, bow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=5)
    ap.add_argument("--min-top", type=int, default=None, help="drop longest-context entries seen fewer times than this")
    ap.add_argument("--min-4", type=int, default=None, help="drop 4-gram entries seen fewer times than this (default 1, or 15 in --prose)")
    ap.add_argument("--min-3", type=int, default=1, help="drop 3-gram entries seen fewer times than this")
    ap.add_argument("--prose", action="store_true", help="stream leak-free prose corpora from build_lexicon.iter_clean_prose_corpora (charlm only)")
    ap.add_argument("--charlm-only", action="store_true", help="only write models/charlm.json without overwriting lexicon-50k.json")
    ap.add_argument("--iam", action="store_true")
    ap.add_argument("--corpus", nargs="*", default=[])
    ap.add_argument("--penpal-txt", help="PenPal training lines as text (otherwise read from penpal_prepared.pt)")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--exclude-held-out", action="store_true",
                    help="also exclude every held-out BRUSH and PenPal text (dev and test writers), without showing it")
    ap.add_argument("--out", default=str(ROOT / "models"))
    a = ap.parse_args()
    out = Path(a.out)
    t0 = time.time()

    if not a.prose and not a.charlm_only:
        F = load_lexicon()
        tot = sum(F.values())
        ws = sorted(F, key=lambda w: (-F[w], w))
        lex = {"count": len(ws), "words": ws, "logp100": [round(math.log(F[w] / tot) * 100) for w in ws]}
        (out / "lexicon-50k.json").write_text(json.dumps(lex, separators=(",", ":")), encoding="utf-8")

    if a.prose:
        ex_full, ex_runs, ex_counts = load_excluded_sets()
        if a.exclude:
            extra_ex = [norm(x) for f in a.exclude for x in Path(f).read_text(encoding="utf-8", errors="ignore").splitlines()]
            for x in extra_ex:
                if x:
                    ex_full.add(x)
                    ex_runs.update(runs(x))
        print(f"Exclusion sets: {ex_counts} (unique lines={len(ex_full):,}, 4-word runs={len(ex_runs):,})", flush=True)
        kept = []
        for name, _lic, _w, src_lines, st in iter_clean_prose_corpora(ex_full, ex_runs, include_wikitext=True):
            kept.extend(src_lines)
            print(f"  {name:22s} | lines={st['lines']:9,d} | toks={st['tokens']:10,d} | excl={st['excluded']:4d}", flush=True)
        min_top = a.min_top if a.min_top is not None else 45
        min_4 = a.min_4 if a.min_4 is not None else 15
        print(f"Total clean prose lines: {len(kept):,} (min_top={min_top}, min_4={min_4}, min_3={a.min_3})", flush=True)
        keep, bow = build_ngram_fast(kept, a.order, min_top=min_top, min_4=min_4, min_3=a.min_3)
    else:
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
            ex += [norm(p) for p in extract_app_practice_prompts()]
        ex_full, ex_runs = set(ex), set().union(*(runs(x) for x in ex)) if ex else set()
        kept = [x for x in lines if x and x not in ex_full and not (runs(x) & ex_runs)]
        print(f"text: {len(kept)} lines, {sum(len(x.split()) for x in kept)} words ({len(lines) - len(kept)} lines excluded or empty)")
        min_top = a.min_top if a.min_top is not None else 2
        min_4 = a.min_4 if a.min_4 is not None else 1
        keep, bow = build_ngram_fast(kept, a.order, min_top=min_top, min_4=min_4, min_3=a.min_3)

    s = pack(keep, bow)
    lm = {"order": a.order, "symbols": SYM, "step": STEP, "entries": sum(map(len, keep.values())), "trie": s}
    if (out / "charlm.json").exists():  # keep the tuned settings; run ml/tune_decoder.mjs again afterwards
        existing_dec = json.loads((out / "charlm.json").read_text()).get("decoder")
        if existing_dec:
            lm["decoder"] = existing_dec
    (out / "charlm.json").write_text(json.dumps(lm, separators=(",", ":")), encoding="utf-8")
    for f in (("charlm.json",) if (a.prose or a.charlm_only) else ("lexicon-50k.json", "charlm.json")):
        print(f"{f}: {(out / f).stat().st_size / 1024:.1f} KB")
    print(f"entries {lm['entries']:,} (built in {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
