"""
Turns the network's character log-probabilities into text.

  - CTC prefix beam search over a tree of prefixes (each prefix is one node, so merging is exact)
  - One language model that gives a probability to every character:
        P(word so far) = w * share of the word list that starts this way  +  (1 - w) * character n-gram (with a floor)
    so unfinished words are scored on the same scale as finished ones, and unknown words are possible but dearer
  - read_passage(): one text per line from several readings of it (different lever lengths)

Settings live in models/charlm.json under "decoder"; ml/tune_decoder.mjs rewrites them.
js/neural-worker.js holds the same algorithm. ml/test_decoder_parity.py checks that both give the same text.
"""
import json
import math
from pathlib import Path

import numpy as np

from model import VOCAB, IDX_TO_CHAR  # noqa: F401  (IDX_TO_CHAR re-exported for older scripts)

NEG = -math.inf
N_SYM = len(VOCAB)  # 39: blank + 38 characters
SPACE = 1
SAFE = "".join(chr(c) for c in range(33, 127) if chr(c) not in '"\\')
DEFAULTS = dict(width=48, alpha=0.6, beta=0.0, gamma=1.5, temperature=1.15, topK=8, minLogProb=-6.0, blankSkip=-0.02, wordShare=0.8, floor=0.08,
                nbest=8, leverSharpness=4.0, entropyGateMin=1.0, entropyRef=0.75)


def levenshtein(a, b) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def compute_cer_wer(refs: list[str], hyps: list[str]):
    c_ed = c_ref = w_ed = w_ref = 0
    for r, h in zip(refs, hyps):
        r_clean = " ".join(r.lower().strip().split())
        h_clean = " ".join(h.lower().strip().split())
        c_ed += levenshtein(r_clean, h_clean)
        c_ref += max(1, len(r_clean))
        rw = r_clean.split()
        hw = h_clean.split()
        w_ed += levenshtein(rw, hw)
        w_ref += max(1, len(rw))
    return (100.0 * c_ed / max(1, c_ref)), (100.0 * w_ed / max(1, w_ref))


def _lae(a: float, b: float) -> float:
    """log(exp(a) + exp(b))"""
    if a == NEG:
        return b
    if b == NEG:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class WordLexicon:
    """Word list + character n-gram. (The name is kept for the scripts that import it.)

    A state is (context, context length, word-list node or -1, n-gram log-prob of the word so far, log-prob already paid)."""

    def __init__(self, json_path: Path, lm_path: Path | None = None):
        json_path = Path(json_path)
        lex = json.loads(json_path.read_text(encoding="utf-8"))
        lm = json.loads(Path(lm_path or json_path.parent / "charlm.json").read_text(encoding="utf-8"))
        self.opts = {**DEFAULTS, **lm.get("decoder", {})}
        self.order = lm["order"]
        sym = {c: i + 1 for i, c in enumerate(lm["symbols"])}
        self.kid: dict[int, int] = {}
        self.mass = [0.0]
        self.word_p = [0.0]
        for w, lp100 in zip(lex["words"], lex["logp100"]):
            p = math.exp(lp100 / 100)
            n = 0
            self.mass[0] += p
            for c in w:
                k = n * N_SYM + sym[c]
                n = self.kid.get(k, 0)
                if not n:
                    n = self.kid[k] = len(self.mass)
                    self.mass.append(0.0)
                    self.word_p.append(0.0)
                self.mass[n] += p
            self.word_p[n] += p
        self.prob: dict[int, float] = {}
        self.bow: dict[int, float] = {}
        code = {c: i for i, c in enumerate(SAFE)}
        s, step, i, ctx = lm["trie"], lm["step"], 0, [0]
        while i < len(s):
            v = code[s[i]]
            if v == 76:
                ctx.pop()
                i += 1
                continue
            inner = v >= 38
            key = ctx[-1] * N_SYM + (v - 38 if inner else v) + 1
            self.prob[key] = -step * code[s[i + 1]]
            i += 2
            if inner:
                self.bow[key] = -step * code[s[i]]
                ctx.append(key)
                i += 1
        self.set_mix(self.opts["wordShare"], self.opts["floor"])

    def set_mix(self, word_share: float, floor: float):
        """floor = share of plain "any character is possible", so names and odd spellings stay affordable"""
        self.w, self.floor = word_share, floor
        self.log_rest = math.log(1 - word_share)
        self.lift = floor / (N_SYM - 1)

    def _char(self, ctx: int, n: int, c: int) -> float:
        return math.log((1 - self.floor) * math.exp(self._ngram(ctx, n, c)) + self.lift)

    def _ngram(self, ctx: int, n: int, c: int) -> float:
        bo = 0.0
        while True:
            p = self.prob.get(ctx * N_SYM + c)
            if p is not None:
                return bo + p
            if n == 0:
                return bo - 9.2
            bo += self.bow.get(ctx, 0.0)
            n -= 1
            ctx %= N_SYM ** n

    def start(self):
        return (SPACE, 1, 0, self.log_rest, 0.0)

    def step(self, st, c: int):
        """-> (new state, log-prob of character c after this state)"""
        ctx, n, node, rest, paid = st
        rest += self._char(ctx, n, c)
        ctx = ctx * N_SYM + c
        n += 1
        if n > self.order - 1:
            n = self.order - 1
            ctx %= N_SYM ** n
        if c == SPACE:
            m = self.word_p[node] if node >= 0 else 0.0
            tot = _lae(math.log(self.w * m / self.mass[0]) if m > 0 else NEG, rest)
            return (ctx, n, 0, self.log_rest, 0.0), tot - paid
        if node >= 0:
            node = self.kid.get(node * N_SYM + c, -1)
        tot = _lae(math.log(self.w * self.mass[node] / self.mass[0]) if node >= 0 else NEG, rest)
        return (ctx, n, node, rest, tot), tot - paid

    def text_logprob(self, text: str) -> float:
        st, tot = self.start(), 0.0
        for ch in text + " ":
            st, d = self.step(st, VOCAB.index(ch))
            tot += d
        return tot


class _Node:
    __slots__ = ("par", "c", "st", "lm", "nw", "nc", "gsum", "pb", "pn", "qb", "qn", "t", "kids", "tot")

    def __init__(self, par, c, st, lm, nw, nc, gsum=0.0):
        self.par, self.c, self.st, self.lm, self.nw, self.nc, self.gsum = par, c, st, lm, nw, nc, gsum
        self.pb = self.pn = self.qb = self.qn = NEG
        self.t = -1
        self.kids = {}
        self.tot = 0.0


def beam_nbest(log_probs: np.ndarray, lexicon: WordLexicon | None = None, **over):
    """-> list of (score, text), best first. Overrides: any key of DEFAULTS."""
    o = {**(lexicon.opts if lexicon else {**DEFAULTS, "alpha": 0.0, "gamma": 0.0}), **over}
    if lexicon is not None:
        lexicon.set_mix(o["wordShare"], o["floor"])
    alpha, beta, gamma = o["alpha"], o["beta"], o["gamma"]
    ent_min, ent_ref = o["entropyGateMin"], o["entropyRef"]
    x = np.asarray(log_probs, dtype=np.float64) / o["temperature"]
    m = x.max(axis=1, keepdims=True)
    x = x - (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))

    frames, prev = [], -2  # skip near-certain blanks, but keep one before each group so double letters survive
    for t in np.nonzero(x[:, 0] < o["blankSkip"])[0].tolist():
        if frames and t > prev + 1:
            frames.append(t - 1)
        frames.append(t)
        prev = t

    root = _Node(None, 0, lexicon.start() if lexicon else None, 0.0, 0, 0, 0.0)
    root.pb = 0.0
    beams = [root]
    for t in frames:
        row = x[t].tolist()
        if ent_min < 1.0:
            ent = 0.0
            for v in row:
                p = math.exp(v)
                if p > 0.0:
                    ent -= p * v
            u = ent / ent_ref if ent_ref > 0.0 else 1.0
            if u < 0.0:
                u = 0.0
            elif u > 1.0:
                u = 1.0
            g_t = ent_min + (1.0 - ent_min) * u
        else:
            g_t = 1.0
        ids = [c for c in range(1, N_SYM) if row[c] >= o["minLogProb"]]
        if len(ids) > o["topK"]:
            ids = sorted(ids, key=lambda c: -row[c])[: o["topK"]]
        nxt = []
        for n in beams:
            tot = _lae(n.pb, n.pn)
            if n.t != t:
                n.t, n.qb, n.qn = t, NEG, NEG
                nxt.append(n)
            n.qb = _lae(n.qb, tot + row[0])
            if n.c:
                n.qn = _lae(n.qn, n.pn + row[n.c])
            for c in ids:
                src = n.pb if c == n.c else tot
                if src == NEG or (c == SPACE and n.c <= SPACE):
                    continue
                k = n.kids.get(c)
                if k is None:
                    st, d = lexicon.step(n.st, c) if lexicon else (None, 0.0)
                    k = n.kids[c] = _Node(n, c, st, n.lm + d * g_t, n.nw + (c == SPACE), n.nc + 1, n.gsum + g_t)
                if k.t != t:
                    k.t, k.qb, k.qn = t, NEG, NEG
                    nxt.append(k)
                k.qn = _lae(k.qn, src + row[c])
        for n in nxt:
            n.pb, n.pn = n.qb, n.qn
            n.tot = _lae(n.pb, n.pn) + alpha * n.lm + beta * n.nw + gamma * n.nc
        nxt.sort(key=lambda n: -n.tot)
        for n in nxt[o["width"]:]:
            n.pb = n.pn = NEG
        beams = nxt[: o["width"]]

    out = []
    for n in beams:
        lm, nw = n.lm, n.nw
        if n.c > SPACE:  # close the last word
            nw += 1
            if lexicon:
                cg = (n.gsum / n.nc) if (ent_min < 1.0 and n.nc > 0) else 1.0
                lm += lexicon.step(n.st, SPACE)[1] * cg
        chars, y = [], n
        while y.par is not None:
            chars.append(VOCAB[y.c])
            y = y.par
        out.append((_lae(n.pb, n.pn) + alpha * lm + beta * nw + gamma * n.nc, "".join(reversed(chars)).strip()))
    out.sort(key=lambda r: -r[0])
    return out


OLD_NAMES = {"beam_width": "width", "top_k_chars": "topK", "blank_skip_thresh": "blankSkip"}
OLD_WEIGHTS = ("lm_weight", "bigram_weight", "lookahead_weight", "split_compounds")  # meant for the previous decoder; ignored


def ctc_prefix_beam_search(log_probs: np.ndarray, lexicon: WordLexicon | None = None, **over) -> str:
    over = {OLD_NAMES.get(k, k): v for k, v in over.items() if k not in OLD_WEIGHTS}
    return beam_nbest(log_probs, lexicon, **over)[0][1]


def ctc_text_logprob(log_probs: np.ndarray, text: str) -> float:
    """log P(text | reading), summed over every alignment (CTC forward algorithm)."""
    T = len(log_probs)
    lab = [0]
    for c in text:
        lab.append(VOCAB.index(c))
        lab.append(0)
    S = len(lab)
    if T == 0 or S > 2 * T + 1:
        return NEG
    lp = np.asarray(log_probs, dtype=np.float64)[:, lab]
    lab_arr = np.asarray(lab, dtype=np.int32)
    skip = np.zeros(S, dtype=bool)
    if S > 3:
        skip[3::2] = lab_arr[3::2] != lab_arr[1:-2:2]
    a = np.full(S, NEG, dtype=np.float64)
    b = np.full(S, NEG, dtype=np.float64)
    a[0] = lp[0, 0]
    if S > 1:
        a[1] = lp[0, 1]
    for t in range(1, T):
        lo = max(0, S - 2 * (T - t))
        hi = min(S - 1, 2 * t + 1)
        if lo > hi:
            return NEG
        b_sl = b[lo : hi + 1]
        np.copyto(b_sl, a[lo : hi + 1])
        if hi > 0:
            s1_lo = max(1, lo)
            np.logaddexp(b_sl[s1_lo - lo :], a[s1_lo - 1 : hi], out=b_sl[s1_lo - lo :])
        if hi > 1:
            s2_lo = max(2, lo)
            sk = skip[s2_lo : hi + 1]
            if sk.any():
                idx = np.nonzero(sk)[0]
                b_sl[s2_lo - lo + idx] = np.logaddexp(b_sl[s2_lo - lo + idx], a[s2_lo - 2 + idx])
        b_sl += lp[t, lo : hi + 1]
        a, b = b, a
    return float(np.logaddexp(a[S - 1], a[S - 2])) if S > 1 else float(a[0])


def combine_nbest(readings, nbests, weights, lexicon: WordLexicon, o) -> str:
    """Best text for one line: each candidate is scored by the language model plus the weighted CTC score of every reading."""
    use = [i for i, w in enumerate(weights) if w > 0]
    if not use:
        return ""
    if len(use) == 1:
        return nbests[use[0]][0][1]
    cands = []
    for i in use:
        for _, t in nbests[i][: o["nbest"]]:
            if t and t not in cands:
                cands.append(t)
    best, best_s = "", NEG
    for t in cands:
        s = o["alpha"] * lexicon.text_logprob(t) + o["beta"] * (t.count(" ") + 1) + o["gamma"] * len(t)
        for i in use:
            s += weights[i] * ctc_text_logprob(readings[i], t)
        if s > best_s:
            best, best_s = t, s
    return best


def read_passage(lines: list[list[np.ndarray | None]], lexicon: WordLexicon, **over):
    """lines[i][k] = reading of line i with lever k (None if it failed). -> (texts, lever weights)

    A lever is judged on the whole passage by its beam score per character; the pen and camera are the same for every line.
    Good levers then vote together on each line, poor ones get no weight."""
    o = {**lexicon.opts, **over}
    nb = [[beam_nbest(r, lexicon, **over) if r is not None else None for r in ln] for ln in lines]
    K = max(map(len, lines), default=0)
    quality = []
    for k in range(K):
        got = [ln[k][0] for ln in nb if k < len(ln) and ln[k] is not None and len(ln[k][0][1]) > 0]
        chars = sum(len(t) for _, t in got)
        quality.append(sum(s for s, _ in got) / chars if chars > 0 else NEG)
    top = max(quality) if quality else NEG
    w = [math.exp(o["leverSharpness"] * (q - top)) if q > NEG else 0.0 for q in quality]
    all_w = sum(w)
    w = [x if x >= 0.05 * all_w else 0.0 for x in w]
    texts = []
    for ln, n in zip(lines, nb):
        lw = [x if k < len(n) and n[k] is not None else 0.0 for k, x in enumerate(w)]
        z = sum(lw)
        texts.append(combine_nbest(ln, n, [x / z for x in lw] if z else lw, lexicon, o))
    total = sum(w)
    weights = [x / total for x in w] if total > 0 else ([1.0 / K] * K if K > 0 else [])
    return texts, weights
