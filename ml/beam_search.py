"""
Fast Blank-Pruned CTC Prefix Beam Search with:
  - 46.7k English Unigram + 10.4k Bigram LM
  - Prefix-Trie Lookahead (guides in-progress words char-by-char, eliminating the delayed LM cliff!)
  - Temperature Scaling (T=1.15) + Beam Width 24 + Double-Space Guard
  - Conservative Bigram-Gated Compound-Word Space Splitter

Mirrors the exact algorithm implemented in js/neural-worker.js.
"""
import json
import math
from pathlib import Path
import numpy as np

from model import VOCAB, IDX_TO_CHAR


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


class WordLexicon:
    def __init__(self, json_path: Path, bigrams_path: Path | None = None):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        self.words: dict[str, float] = {}
        self.prefix_max_lp: dict[str, float] = {}
        for w, lp100 in zip(data["words"], data["logp100"]):
            lp = lp100 / 100.0
            self.words[w] = lp
            for k in range(1, len(w) + 1):
                pref = w[:k]
                prev_lp = self.prefix_max_lp.get(pref)
                if prev_lp is None or lp > prev_lp:
                    self.prefix_max_lp[pref] = lp

        self.bigrams: dict[str, float] = {}
        if bigrams_path is None:
            cand = json_path.parent / "bigrams.json"
            if cand.exists():
                bigrams_path = cand
        if bigrams_path and bigrams_path.exists():
            bdata = json.loads(bigrams_path.read_text(encoding="utf-8"))
            for k, v in bdata.get("bigrams", {}).items():
                self.bigrams[k] = v / 100.0

    def word_bonus(self, word: str, prev_word: str = "", bigram_weight: float = 0.65) -> float:
        w = word.replace("'", "")
        if not w:
            return 0.0
        lp = self.words.get(w)
        score = max(0.25, 2.2 + 0.14 * lp) if lp is not None else -0.55
        if prev_word and self.bigrams:
            pw = prev_word.replace("'", "")
            bg = self.bigrams.get(f"{pw} {w}")
            if bg is not None:
                score += bigram_weight * bg
        return score

    def prefix_lookahead_bonus(self, partial_word: str) -> float:
        w = partial_word.replace("'", "")
        if not w:
            return 0.0
        mlp = self.prefix_max_lp.get(w)
        if mlp is not None:
            return max(0.25, 2.2 + 0.14 * mlp)
        return -0.55

    def split_merged_words(self, text: str) -> str:
        """
        Conservative post-pass for CTC's #1 error (' ' -> <DEL>):
        Splits OOV or ultra-rare merged tokens ONLY when both halves form a
        verified high-confidence English bigram (bg >= 0.70).
        """
        if not text:
            return text
        out = []
        for tok in text.split():
            clean = tok.replace("'", "")
            if len(clean) < 5 or self.words.get(clean, -99.0) > -12.0 or "'" in tok:
                out.append(tok)
                continue
            best_split = None
            best_score = -1e9
            for k in range(1, len(clean)):
                a, b = clean[:k], clean[k:]
                if (len(a) == 1 and a not in ("a", "i")) or (len(b) == 1 and b not in ("a", "i")):
                    continue
                lpa = self.words.get(a)
                lpb = self.words.get(b)
                if lpa is None or lpb is None:
                    continue
                bg = self.bigrams.get(f"{a} {b}", 0.0)
                if bg < 0.70 or lpa < -9.5 or lpb < -9.5:
                    continue
                sc = lpa + lpb + 5.0 * bg
                if sc > best_score:
                    best_score = sc
                    best_split = (a, b)
            if best_split is not None:
                out.extend(best_split)
            else:
                out.append(tok)
        return " ".join(out)


def _logsumexp2(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _last_two_words(pref: str) -> tuple[str, str]:
    s = pref.rstrip()
    if not s:
        return "", ""
    sp1 = s.rfind(" ")
    if sp1 < 0:
        return "", s
    last_w = s[sp1 + 1 :]
    sp2 = s.rfind(" ", 0, sp1)
    prev_w = s[sp2 + 1 : sp1] if sp2 >= 0 else s[:sp1]
    return prev_w, last_w


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    lexicon: WordLexicon | None = None,
    beam_width: int = 24,
    lm_weight: float = 1.35,
    bigram_weight: float = 0.65,
    lookahead_weight: float = 0.85,
    temperature: float = 1.15,
    top_k_chars: int = 6,
    blank_skip_thresh: float = -0.02,
    split_compounds: bool = True,
) -> str:
    """
    Blank-Pruned CTC Prefix Beam Search with Prefix-Trie Lookahead,
    Temperature Scaling, Bigram Scoring, and Double-Space Guard.
    """
    T, C = log_probs.shape

    # Optional temperature scaling (softens over-confident acoustic spikes so lexicon can rescue 1-letter ties)
    if abs(temperature - 1.0) > 1e-3:
        scaled = log_probs / float(temperature)
        m = scaled.max(axis=-1, keepdims=True)
        lp_work = scaled - (m + np.log(np.sum(np.exp(scaled - m), axis=-1, keepdims=True)))
    else:
        lp_work = log_probs

    # Blank-frame pruning (preserves 1 blank separator between non-blank clusters for double letters!)
    if blank_skip_thresh < 0.0:
        kept = []
        prev_t = -2
        for t in range(T):
            if lp_work[t, 0] < blank_skip_thresh:
                if kept and t > prev_t + 1:
                    kept.append(t - 1)
                kept.append(t)
                prev_t = t
        if not kept:
            return ""
    else:
        kept = range(T)

    # beams: dict[prefix -> (pb, pnb, committed_lm, lookahead_lm)]
    beams: dict[str, tuple[float, float, float, float]] = {"": (0.0, -math.inf, 0.0, 0.0)}

    for t in kept:
        row = lp_work[t]
        p_b_step = float(row[0])
        top_ids = np.argpartition(row[1:], -top_k_chars)[-top_k_chars:] + 1
        next_beams: dict[str, list[float]] = {}

        def _upd(pref: str, pb: float, pnb: float, c_lm: float, la_lm: float):
            cur = next_beams.get(pref)
            if cur is None:
                next_beams[pref] = [pb, pnb, c_lm, la_lm]
            else:
                cur[0] = _logsumexp2(cur[0], pb)
                cur[1] = _logsumexp2(cur[1], pnb)
                cur[2] = c_lm
                cur[3] = la_lm

        for pref, (pb, pnb, c_lm, la_lm) in beams.items():
            p_tot = _logsumexp2(pb, pnb)
            _upd(pref, p_tot + p_b_step, -math.inf, c_lm, la_lm)

            last_ch = pref[-1] if pref else ""
            for idx in top_ids:
                lp = float(row[idx])
                if lp < -9.0:
                    continue
                ch = IDX_TO_CHAR[int(idx)]
                if ch == last_ch:
                    _upd(pref, -math.inf, pnb + lp, c_lm, la_lm)
                    # Guard against double-space beam pollution!
                    if pb > -math.inf and ch != " ":
                        new_pref = pref + ch
                        new_la = la_lm
                        if lexicon is not None and lookahead_weight > 0:
                            sp = new_pref.rfind(" ")
                            cur_w = new_pref[sp + 1 :] if sp >= 0 else new_pref
                            new_la = lookahead_weight * lm_weight * lexicon.prefix_lookahead_bonus(cur_w)
                        _upd(new_pref, -math.inf, pb + lp, c_lm, new_la)
                else:
                    if ch == " " and (not pref or last_ch == " "):
                        continue
                    new_pref = pref + ch
                    if ch == " ":
                        new_c_lm = c_lm
                        if lexicon is not None:
                            prev_w, last_w = _last_two_words(pref)
                            new_c_lm = c_lm + lm_weight * lexicon.word_bonus(last_w, prev_w, bigram_weight)
                        _upd(new_pref, -math.inf, p_tot + lp, new_c_lm, 0.0)
                    else:
                        new_la = 0.0
                        if lexicon is not None and lookahead_weight > 0:
                            sp = new_pref.rfind(" ")
                            cur_w = new_pref[sp + 1 :] if sp >= 0 else new_pref
                            new_la = lookahead_weight * lm_weight * lexicon.prefix_lookahead_bonus(cur_w)
                        _upd(new_pref, -math.inf, p_tot + lp, c_lm, new_la)

        scored = sorted(
            next_beams.items(),
            key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]) + kv[1][2] + kv[1][3],
            reverse=True,
        )[:beam_width]
        beams = {k: (v[0], v[1], v[2], v[3]) for k, v in scored}

    best_pref = ""
    best_score = -math.inf
    for pref, (pb, pnb, c_lm, _) in beams.items():
        clean = pref.strip()
        final_lm = c_lm
        if lexicon is not None and clean and not pref.endswith(" "):
            prev_w, last_w = _last_two_words(clean)
            final_lm += lm_weight * lexicon.word_bonus(last_w, prev_w, bigram_weight)
        sc = _logsumexp2(pb, pnb) + final_lm
        if sc > best_score:
            best_score = sc
            best_pref = clean

    if lexicon is not None and split_compounds and best_pref:
        best_pref = lexicon.split_merged_words(best_pref)
    return best_pref
