"""
Turns the network's character log-probabilities into text.

  - CTC prefix beam search over a tree of prefixes (each prefix is one node, so merging is exact)
  - One language model that gives a probability to every character:
        P(word so far) = w * (lexicon trie + 0-KB geometric <NUM> state) + (1 - w) * character n-gram (with a floor)
    and optionally blends Modified Kneser-Ney word bigrams (`models/wordlm.bin`, PTWLM001 CSR)
    at word boundaries (SPACE) for in-vocabulary words and <NUM>, while keeping OOV words strictly
    on the char n-gram branch (0% OOV regression).
  - read_passage(): one text per line from several readings of it (different lever lengths)

Settings live in models/charlm.json / models/pentop-v4-stereo-meta.json / models/pentop-ctc-meta.json
under "decoder". js/neural-worker.js holds the exact same algorithm; ml/test_decoder_parity.py verifies
bit-for-bit parity between Python and JS.
"""
import array
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

from model import VOCAB, IDX_TO_CHAR  # noqa: F401  (IDX_TO_CHAR re-exported for older scripts)

NEG = -math.inf
N_SYM = len(VOCAB)  # 39: blank + 38 characters
SPACE = 1
DIGIT_LO = 28       # '0'
DIGIT_HI = 37       # '9'
BOS_WID = 0         # <s>
NUM_WID = 1         # <NUM>
P_NUM = 0.015       # Total IV prior mass for 1-6 digit numbers
Q_NUM = 0.62        # Geometric continuation ratio per extra digit
NUM_MAX_LEN = 6     # Max digits modeled by <NUM> (7+ falls back to char n-gram)
ONE_MINUS_P_NUM = 1.0 - P_NUM

NUM_PREF_MASS = [0.0] + [P_NUM * (Q_NUM ** (k - 1)) * (0.1 ** k) for k in range(1, NUM_MAX_LEN + 1)]
NUM_SUB_LOGP = [NEG] + [math.log((1.0 - Q_NUM) * (Q_NUM ** (k - 1)) * (0.1 ** k)) for k in range(1, NUM_MAX_LEN + 1)]
NUM_UNI_LOGP = [NEG] + [math.log(P_NUM) + NUM_SUB_LOGP[k] for k in range(1, NUM_MAX_LEN + 1)]

SAFE = "".join(chr(c) for c in range(33, 127) if chr(c) not in '"\\')
CHAR_TO_ID = {c: i for i, c in enumerate(VOCAB)}
DEFAULTS = dict(
    width=48,
    alpha=0.6,
    beta=0.0,
    gamma=1.5,
    temperature=1.15,
    topK=8,
    minLogProb=-6.0,
    blankSkip=-0.02,
    wordShare=0.8,
    floor=0.08,
    bigramWeight=0.0,
    eosWeight=0.0,
    nbest=8,
    leverSharpness=4.0,
    entropyGateMin=1.0,
    entropyRef=0.75,
)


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


def _tempered(log_probs: np.ndarray, temperature: float) -> np.ndarray:
    """Log-probabilities scaled by temperature and re-normalized via log-softmax (float64)."""
    x = np.asarray(log_probs, dtype=np.float64)
    if abs(temperature - 1.0) < 1e-9:
        return x
    x = x / temperature
    m = x.max(axis=1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))


class WordBigramLM:
    """
    Browser-native CSR Modified Kneser-Ney word bigram LM (`models/wordlm.bin`, magic `PTWLM001`).

    Binary little-endian layout:
      [0..7]   magic "PTWLM001"
      [8..11]  uint32 vocabSize (V; 0=<s>, 1=<NUM>, 2..V-1=lexicon words)
      [12..15] uint32 numBigrams (M)
      [16..19] float32 quantStep
      [20..23] uint32 strBytes
      [24..]   uint8[V] uniLogP | uint8[V] bow | 0..3B pad (4B align)
               uint32[V+1] rowPtr | uint16[M] colWid | uint8[M] biLogP | utf8[strBytes] vocab
    """

    def __init__(self, raw_bytes: bytes):
        if len(raw_bytes) < 24 or raw_bytes[:8] not in (b"PTWLM001", b"PTWLM002"):
            raise ValueError("Invalid wordlm.bin header (expected PTWLM001 or PTWLM002)")
        has_eos = raw_bytes[:8] == b"PTWLM002"
        vocab_size, num_bigrams, step, str_bytes = struct.unpack("<IIfI", raw_bytes[8:24])
        self.vocab_size = int(vocab_size)
        self.num_bigrams = int(num_bigrams)
        self.step = float(step)

        uni_off = 24
        bow_off = uni_off + vocab_size
        if has_eos:
            eos_off = bow_off + vocab_size
            row_ptr_off = (eos_off + vocab_size + 3) & ~3
        else:
            eos_off = -1
            row_ptr_off = (bow_off + vocab_size + 3) & ~3
        col_wid_off = row_ptr_off + 4 * (vocab_size + 1)
        bi_off = col_wid_off + 2 * num_bigrams
        str_off = bi_off + num_bigrams
        if str_off + str_bytes > len(raw_bytes):
            raise ValueError("Truncated wordlm.bin payload")

        self.uni_q = raw_bytes[uni_off:bow_off]
        self.bow_q = raw_bytes[bow_off : bow_off + vocab_size]
        self.eos_q = raw_bytes[eos_off : eos_off + vocab_size] if has_eos else None

        row_ptr = array.array("I")
        row_ptr.frombytes(raw_bytes[row_ptr_off:col_wid_off])
        col_wid = array.array("H")
        col_wid.frombytes(raw_bytes[col_wid_off:bi_off])
        if sys.byteorder != "little":
            row_ptr.byteswap()
            col_wid.byteswap()
        self.row_ptr = row_ptr
        self.col_wid = col_wid
        self.bi_q = raw_bytes[bi_off:str_off]
        self._vocab_tmp = raw_bytes[str_off : str_off + str_bytes].decode("utf-8").split("\n")

        # Exact integer-histogram median of eos_q[1..V-1] so line-end OOV (-1) gets neutral EOS log-prob (not 0.0)
        eos_oov_q = 0
        if self.eos_q is not None and vocab_size > 1:
            hist = [0] * 256
            for i in range(1, vocab_size):
                hist[self.eos_q[i]] += 1
            target = (vocab_size - 1) >> 1
            acc = 0
            for q in range(256):
                acc += hist[q]
                if acc > target:
                    eos_oov_q = q
                    break
        self.eos_oov_q = eos_oov_q

    def pop_vocab(self) -> list[str]:
        v = self._vocab_tmp
        self._vocab_tmp = []
        return v

    def eos_log_prob(self, last_wid: int) -> float:
        if self.eos_q is None or last_wid == 0:
            return 0.0
        if last_wid < 0 or last_wid >= self.vocab_size:
            return -self.step * self.eos_oov_q
        return -self.step * self.eos_q[last_wid]

    def log_prob(self, prev_wid: int, cur_wid: int) -> float:
        if cur_wid < 1 or cur_wid >= self.vocab_size:
            return NEG
        if prev_wid < 0 or prev_wid >= self.vocab_size:
            return -self.step * self.uni_q[cur_wid]
        row_ptr = self.row_ptr
        col_wid = self.col_wid
        lo = row_ptr[prev_wid]
        hi = row_ptr[prev_wid + 1] - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            w = col_wid[mid]
            if w == cur_wid:
                return -self.step * self.bi_q[mid]
            if w < cur_wid:
                lo = mid + 1
            else:
                hi = mid - 1
        return -self.step * (self.bow_q[prev_wid] + self.uni_q[cur_wid])


class WordLexicon:
    """Word list + 0-KB geometric <NUM> + character n-gram + optional CSR word bigram LM.

    A state is (ctx, n, trie_node or -1, num_len or -1, prev_wid or -1, rest, paid)."""

    def __init__(
        self,
        json_path: Path,
        lm_path: Path | None = None,
        wordlm_path: Path | None | bool = None,
        use_num: bool = True,
    ):
        json_path = Path(json_path)
        lex = json.loads(json_path.read_text(encoding="utf-8"))
        lm = json.loads(Path(lm_path or json_path.parent / "charlm.json").read_text(encoding="utf-8"))
        self.opts = {**DEFAULTS, **lm.get("decoder", {})}
        self.order = lm["order"]
        self.use_num = bool(use_num)
        sym = {c: i + 1 for i, c in enumerate(lm["symbols"])}
        self.sym = sym
        self.kid: dict[int, int] = {}
        self.mass = [0.0]
        self.word_p = [0.0]
        for w, lp100 in zip(lex["words"], lex["logp100"]):
            if self.use_num and w.isdigit():
                continue  # disjoint from geometric <NUM> state
            p = math.exp(lp100 / 100)
            n = 0
            self.mass[0] += p
            for c in w:
                cid = sym.get(c)
                if cid is None:
                    n = -1
                    break
                k = n * N_SYM + cid
                nxt = self.kid.get(k, 0)
                if not nxt:
                    nxt = self.kid[k] = len(self.mass)
                    self.mass.append(0.0)
                    self.word_p.append(0.0)
                n = nxt
                self.mass[n] += p
            if n >= 0:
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

        # Optional CSR word bigram LM (`models/wordlm.bin`)
        self.wordlm: WordBigramLM | None = None
        self.bigram_size = 0
        self.node_to_wid = [-1] * len(self.mass)
        wlm_candidate = None
        if wordlm_path is False:
            wlm_candidate = None
        elif wordlm_path is not None:
            wlm_candidate = Path(wordlm_path)
        else:
            auto_p = json_path.parent / "wordlm.bin"
            if auto_p.exists():
                wlm_candidate = auto_p
        if wlm_candidate is not None and wlm_candidate.exists():
            wlm = WordBigramLM(wlm_candidate.read_bytes())
            vocab_list = wlm.pop_vocab()
            for wid in range(2, len(vocab_list)):
                w = vocab_list[wid]
                n = 0
                for c in w:
                    cid = sym.get(c)
                    if cid is None:
                        n = -1
                        break
                    n = self.kid.get(n * N_SYM + cid, -1)
                    if n < 0:
                        break
                if n >= 0 and self.word_p[n] > 0.0:
                    self.node_to_wid[n] = wid
            self.wordlm = wlm
            self.bigram_size = wlm.num_bigrams

        self.set_mix(self.opts["wordShare"], self.opts["floor"], self.opts.get("bigramWeight", 0.0), self.opts.get("eosWeight", 0.0))

    def set_mix(self, word_share: float, floor: float, bigram_weight: float = 0.0, eos_weight: float = 0.0):
        """floor = share of plain "any character is possible", so names and odd spellings stay affordable"""
        self.w = float(word_share)
        self.log_w = math.log(self.w) if self.w > 0.0 else NEG
        self.floor = float(floor)
        self.log_rest = math.log(1.0 - self.w) if self.w < 1.0 else NEG
        self.lift = self.floor / (N_SYM - 1)
        self.bi_w = min(1.0, float(bigram_weight)) if (self.wordlm is not None and bigram_weight > 0.0) else 0.0
        self.eos_w = float(eos_weight) if (self.wordlm is not None and self.wordlm.eos_q is not None and eos_weight > 0.0) else 0.0

    def eos_bonus(self, last_wid: int) -> float:
        if self.eos_w <= 0.0 or last_wid == 0:
            return 0.0
        return self.eos_w * self.wordlm.eos_log_prob(last_wid)

    def _char(self, ctx: int, n: int, c: int) -> float:
        return math.log((1.0 - self.floor) * math.exp(self._ngram(ctx, n, c)) + self.lift)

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

    def word_id(self, word: str) -> int:
        if self.use_num and word.isdigit() and 1 <= len(word) <= NUM_MAX_LEN:
            return NUM_WID
        n = 0
        for c in word:
            cid = self.sym.get(c)
            if cid is None:
                return -1
            n = self.kid.get(n * N_SYM + cid, -1)
            if n < 0:
                return -1
        return self.node_to_wid[n] if (n >= 0 and self.word_p[n] > 0.0) else -1

    def start(self, init_prev_wid: int = BOS_WID):
        return (SPACE, 1, 0, 0 if self.use_num else -1, init_prev_wid, self.log_rest, 0.0)

    def step(self, st, c: int):
        """-> (new state, log-prob of character c after this state)"""
        ctx, n, node, num_len, prev_wid, rest, paid = st
        rest += self._char(ctx, n, c)
        ctx = ctx * N_SYM + c
        n += 1
        if n > self.order - 1:
            n = self.order - 1
            ctx %= N_SYM ** n

        if c == SPACE:
            lex_branch = NEG
            cur_wid = -1
            if self.use_num and num_len >= 1:
                cur_wid = NUM_WID
                logp_uni = NUM_UNI_LOGP[num_len]
                if self.bi_w >= 1.0:
                    logp_word = self.wordlm.log_prob(prev_wid, NUM_WID) + NUM_SUB_LOGP[num_len]
                elif self.bi_w > 0.0:
                    logp_bi = self.wordlm.log_prob(prev_wid, NUM_WID) + NUM_SUB_LOGP[num_len]
                    logp_word = (1.0 - self.bi_w) * logp_uni + self.bi_w * logp_bi
                else:
                    logp_word = logp_uni
                if self.log_w > NEG:
                    lex_branch = self.log_w + logp_word
            elif node >= 0 and self.word_p[node] > 0.0:
                cur_wid = self.node_to_wid[node]
                iv_scale = ONE_MINUS_P_NUM if self.use_num else 1.0
                logp_uni = math.log(iv_scale * self.word_p[node] / self.mass[0])
                if self.bi_w >= 1.0 and cur_wid >= 2:
                    logp_word = self.wordlm.log_prob(prev_wid, cur_wid)
                elif self.bi_w > 0.0 and cur_wid >= 2:
                    logp_bi = self.wordlm.log_prob(prev_wid, cur_wid)
                    logp_word = (1.0 - self.bi_w) * logp_uni + self.bi_w * logp_bi
                else:
                    logp_word = logp_uni
                if self.log_w > NEG:
                    lex_branch = self.log_w + logp_word
            tot = _lae(lex_branch, rest)
            return (ctx, n, 0, 0 if self.use_num else -1, cur_wid, self.log_rest, 0.0), tot - paid

        # Non-space character
        if self.use_num and DIGIT_LO <= c <= DIGIT_HI and 0 <= num_len < NUM_MAX_LEN:
            num_len = num_len + 1
        else:
            num_len = -1
        if node >= 0:
            node = self.kid.get(node * N_SYM + c, -1)

        iv_mass = 0.0
        if node >= 0:
            iv_scale = ONE_MINUS_P_NUM if self.use_num else 1.0
            iv_mass += iv_scale * self.mass[node] / self.mass[0]
        if self.use_num and num_len >= 1:
            iv_mass += NUM_PREF_MASS[num_len]
        lex_branch = (self.log_w + math.log(iv_mass)) if (iv_mass > 0.0 and self.log_w > NEG) else NEG
        tot = _lae(lex_branch, rest)
        return (ctx, n, node, num_len, prev_wid, rest, tot), tot - paid

    def text_logprob(self, text: str) -> float:
        st, tot = self.start(), 0.0
        for ch in text + " ":
            cid = self.sym.get(ch)
            if cid is None:
                continue
            st, d = self.step(st, cid)
            tot += d
        tot += self.eos_bonus(st[4])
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
    """-> list of (score, text), deduplicated by trimmed text, best first. Overrides: any key of DEFAULTS."""
    o = {**(lexicon.opts if lexicon else {**DEFAULTS, "alpha": 0.0, "gamma": 0.0}), **over}
    if lexicon is not None:
        lexicon.set_mix(o["wordShare"], o["floor"], o.get("bigramWeight", 0.0), o.get("eosWeight", 0.0))
    alpha, beta, gamma = o["alpha"], o["beta"], o["gamma"]
    ent_min, ent_ref = o["entropyGateMin"], o["entropyRef"]
    init_prev_wid = o.get("initPrevWid", BOS_WID)

    x = np.asarray(log_probs, dtype=np.float64) / o["temperature"]
    m = x.max(axis=1, keepdims=True)
    x = x - (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))

    frames, prev = [], -2  # skip near-certain blanks, but keep one before each group so double letters survive
    for t in np.nonzero(x[:, 0] < o["blankSkip"])[0].tolist():
        if frames and t > prev + 1:
            frames.append(t - 1)
        frames.append(t)
        prev = t
    if len(frames) < len(x):
        kept_mask = np.zeros(len(x), dtype=bool)
        if frames:
            kept_mask[frames] = True
        skipped_blank_lp = float(x[~kept_mask, 0].sum())
    else:
        skipped_blank_lp = 0.0

    root = _Node(None, 0, lexicon.start(init_prev_wid) if lexicon else None, 0.0, 0, 0, 0.0)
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

    best_by_text: dict[str, float] = {}
    for n in beams:
        lm_sum, nw = n.lm, n.nw
        end_st = n.st
        cg = (n.gsum / n.nc) if (ent_min < 1.0 and n.nc > 0) else 1.0
        if n.c > SPACE:  # close the last word
            nw += 1
            if lexicon:
                end_st, d_end = lexicon.step(n.st, SPACE)
                lm_sum += d_end * cg
        if lexicon and end_st is not None:
            lm_sum += lexicon.eos_bonus(end_st[4]) * cg
        # Exclude trailing SPACE from character bonus so "hello " never earns +gamma over "hello"
        eff_nc = n.nc - 1 if n.c == SPACE else n.nc
        chars, y = [], n
        while y.par is not None:
            chars.append(VOCAB[y.c])
            y = y.par
        text = "".join(reversed(chars)).strip()
        score = _lae(n.pb, n.pn) + skipped_blank_lp + alpha * lm_sum + beta * nw + gamma * eff_nc
        prev_best = best_by_text.get(text)
        if prev_best is None or score > prev_best:
            best_by_text[text] = score
    out = [(score, text) for text, score in best_by_text.items()]
    out.sort(key=lambda r: (-r[0], r[1]))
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
        cid = CHAR_TO_ID.get(c)
        if cid is None or cid == 0:
            continue
        lab.append(cid)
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
    lexicon.set_mix(o["wordShare"], o["floor"], o.get("bigramWeight", 0.0), o.get("eosWeight", 0.0))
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
    line_max_len = [
        max((len(ln[k][0][1]) for k in range(len(ln)) if ln[k] is not None), default=0)
        for ln in nb
    ]
    quality = []
    for k in range(K):
        score_sum, chars = 0.0, 0.0
        for i, ln in enumerate(nb):
            if k < len(ln) and ln[k] is not None and len(ln[k][0][1]) > 0:
                s, t = ln[k][0]
                score_sum += s
                chars += max(len(t), 0.6 * line_max_len[i])
        quality.append(score_sum / chars if chars > 0 else NEG)
    top = max(quality) if quality else NEG
    w = [math.exp(o["leverSharpness"] * (q - top)) if q > NEG else 0.0 for q in quality]
    all_w = sum(w)
    w = [x if x >= 0.05 * all_w else 0.0 for x in w]
    texts = []
    temp = o["temperature"]
    for ln, n in zip(lines, nb):
        lw = [x if k < len(n) and n[k] is not None else 0.0 for k, x in enumerate(w)]
        z = sum(lw)
        n_use = sum(1 for x in lw if x > 0.0)
        t_ln = [_tempered(r, temp) if r is not None else None for r in ln] if n_use > 1 else ln
        texts.append(combine_nbest(t_ln, n, [x / z for x in lw] if z else lw, lexicon, o))
    total = sum(w)
    weights = [x / total for x in w] if total > 0 else ([1.0 / K] * K if K > 0 else [])
    return texts, weights
