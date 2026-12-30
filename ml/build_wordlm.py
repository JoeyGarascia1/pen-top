#!/usr/bin/env python3
"""
Build a browser-native CSR Modified Kneser-Ney Word Bigram Language Model (`models/wordlm.bin`).

Uses the exact same leak-free written-English prose corpora and zero-leakage exclusion sets
as `ml/build_lexicon.py` (dropping any sentence matching or sharing a 4-word run with
`v2_dataset.pt["val_phrases"]`, `penpal_prepared.pt["val"]`, or `PERSONAL_FT_PROMPTS`).

Vocabulary alignment:
  - wid 0       : "<s>"   (BOS / start-of-line)
  - wid 1       : "<NUM>" (any 1-6 digit integer token; matched to geometric <NUM> in decoder)
  - wid 2..V-1  : exact words of `models/lexicon-50k.json` in order (V <= 65535 -> uint16)

Binary little-endian format (`models/wordlm.bin`, magic b"PTWLM002"):
  Offset 0..7   : magic         8B ASCII "PTWLM002"
  Offset 8..11  : vocabSize     uint32 (V, includes <s> and <NUM>)
  Offset 12..15 : numBigrams    uint32 (M, total kept CSR entries)
  Offset 16..19 : quantStep     float32 (e.g. 0.06 nats/step; range [0, -15.30] nats)
  Offset 20..23 : strBytes      uint32 (UTF-8 byte length of '\\n'-joined vocab strings)
  Offset 24     : uniLogP       uint8[V]       (-round(logP_uni / quantStep), clamped [0,255])
  Offset 24+V   : bow           uint8[V]       (-round(log_bow  / quantStep), clamped [0,255])
  Offset 24+2*V : eosQ          uint8[V]       (-round(logP(</s>|u) / quantStep), clamped [0,255])
  Padding       : (4 - ((24 + 3*V) % 4)) % 4 zero bytes so rowPtr is strictly 4-byte aligned
  rowPtrOff     : rowPtr        uint32[V + 1]  (CSR row start offsets into colWid / biLogP)
  colWidOff     : colWid        uint16[M]      (target wid, strictly ascending per row for bsearch)
  biLogPOff     : biLogP        uint8[M]       (-round(logP_bi  / quantStep), clamped [0,255])
  strOff        : vocabStrings  uint8[strBytes] (UTF-8 '\\n'-joined vocab, discarded after init)

Lookup rule (identical in `ml/beam_search.py` and `js/neural-worker.js`):
  - If curWid < 1 or curWid >= V: -Infinity
  - If prevWid < 0 or prevWid >= V: -quantStep * uniLogP[curWid]
  - Binary search colWid[rowPtr[prevWid] .. rowPtr[prevWid+1] - 1] for curWid:
      - Found at mid: -quantStep * biLogP[mid]
      - Not found:    -quantStep * (bow[prevWid] + uniLogP[curWid])
  - End-of-line EOS (`lastWid >= 1`): -quantStep * eosQ[lastWid]
"""
import argparse
import array
import json
import math
import struct
import time
from pathlib import Path

import numpy as np

from build_lexicon import (
    LEX_OUT,
    ROOT,
    iter_clean_prose_corpora,
    load_excluded_sets,
)

MAGIC = b"PTWLM002"
BOS_WID = 0
NUM_WID = 1
P_NUM_PRIOR = 0.015
WORDLM_OUT = ROOT / "models" / "wordlm.bin"


def _encode_corpus_bigrams(
    lines: list[str], word_to_wid: dict[str, int], vocab_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract sorted unique uint32 packed bigram keys `(u << 16) | v`, exact int64 counts, and `(last_wid, </s>)` counts."""
    buf = array.array("I")
    eos_counts = np.zeros(vocab_size, dtype=np.int64)
    get_wid = word_to_wid.get
    for ln in lines:
        toks = ln.split()
        prev = BOS_WID
        for tok in toks:
            if tok.isdigit():
                wid = NUM_WID if 1 <= len(tok) <= 6 else -1
            else:
                wid = get_wid(tok, -1)
            if wid >= 1 and prev >= 0:
                buf.append((prev << 16) | wid)
            prev = wid
        if prev >= 1:
            eos_counts[prev] += 1
    if not buf:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int64), eos_counts
    arr = np.frombuffer(buf, dtype=np.uint32)
    keys, counts = np.unique(arr, return_counts=True)
    return keys, counts.astype(np.int64), eos_counts


def _merge_sorted_counts(pairs: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Merge multiple sorted (keys, counts) arrays into one sorted (keys, sum_counts)."""
    pairs = [(k, c) for k, c in pairs if len(k) > 0]
    if not pairs:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.int64)
    if len(pairs) == 1:
        return pairs[0]
    all_k = np.concatenate([k for k, _ in pairs])
    all_c = np.concatenate([c for _, c in pairs])
    order = np.argsort(all_k, kind="mergesort")
    all_k = all_k[order]
    all_c = all_c[order]
    uniq_idx = np.empty(len(all_k), dtype=bool)
    uniq_idx[0] = True
    uniq_idx[1:] = all_k[1:] != all_k[:-1]
    starts = np.nonzero(uniq_idx)[0]
    keys = all_k[starts]
    counts = np.add.reduceat(all_c, starts)
    return keys, counts


def _fit_mkn(
    keys: np.ndarray,
    counts: np.ndarray,
    vocab_size: int,
    lex_probs: np.ndarray,
    eos_counts: np.ndarray | None = None,
):
    """
    Fit exact Modified Kneser-Ney bigram statistics on sorted unique `(u<<16)|v` keys & integer counts,
    plus exact Modified Kneser-Ney end-of-line `P(</s> | u)` probabilities from `(last_wid, </s>)` counts.
    Returns dict with `u, v, c, c_u, c_tot_u, lam, p_uni, p_bi, p_eos, p_cont_eos, discounts`.
    """
    u = (keys >> 16).astype(np.int32)
    v = (keys & 0xFFFF).astype(np.int32)

    n1 = int(np.sum(counts == 1))
    n2 = int(np.sum(counts == 2))
    n3 = int(np.sum(counts == 3))
    n4 = int(np.sum(counts == 4))
    y = n1 / max(1.0, n1 + 2.0 * n2)
    d1 = float(np.clip(1.0 - 2.0 * y * (n2 / max(1.0, n1)), 0.35, 0.95))
    d2 = float(np.clip(2.0 - 3.0 * y * (n3 / max(1.0, n2)), 0.85, 1.85))
    d3 = float(np.clip(3.0 - 4.0 * y * (n4 / max(1.0, n3)), 1.15, 2.65))

    # Continuation unigram probability P_kn(v) proportional to N_{1+}(., v)
    n1plus_v = np.bincount(v, minlength=vocab_size).astype(np.float64)
    n1plus_v[0] = 0.0
    total_types = float(n1plus_v.sum())
    # Smooth with tiny Dirichlet alpha=0.05 so zero-count lexicon words stay finite
    p_cont = (n1plus_v + 0.05) / (total_types + 0.05 * (vocab_size - 1))
    p_cont[0] = 0.0
    # Light 3% blend with lexicon prior so modern/curated words have sensible backoff
    p_uni = 0.97 * p_cont + 0.03 * lex_probs
    p_uni[0] = 0.0
    p_uni /= p_uni.sum()

    # Per-history totals and discount counts
    c_u = np.bincount(u, weights=counts.astype(np.float64), minlength=vocab_size)
    n1_u = np.bincount(u[counts == 1], minlength=vocab_size).astype(np.float64)
    n2_u = np.bincount(u[counts == 2], minlength=vocab_size).astype(np.float64)
    n3_u = np.bincount(u[counts >= 3], minlength=vocab_size).astype(np.float64)

    lam = np.ones(vocab_size, dtype=np.float64)
    seen_u = c_u > 0
    lam[seen_u] = (d1 * n1_u[seen_u] + d2 * n2_u[seen_u] + d3 * n3_u[seen_u]) / c_u[seen_u]
    lam = np.clip(lam, 1e-6, 1.0)

    disc = np.where(counts == 1, d1, np.where(counts == 2, d2, d3))
    p_bi = np.maximum(0.0, counts - disc) / c_u[u] + lam[u] * p_uni[v]

    # Exact Modified Kneser-Ney end-of-line P(</s> | u) using total outgoing counts c_tot(u) = c_u(u) + c_eos(u)
    eos_arr = np.zeros(vocab_size, dtype=np.int64) if eos_counts is None else np.asarray(eos_counts, dtype=np.int64).copy()
    eos_arr[0] = 0
    eos_f = eos_arr.astype(np.float64)
    n1plus_eos = float(np.sum(eos_arr > 0))
    p_cont_eos = (n1plus_eos + 0.05) / (total_types + n1plus_eos + 0.05 * vocab_size)

    c_tot_u = c_u + eos_f
    n1_tot = n1_u + (eos_arr == 1).astype(np.float64)
    n2_tot = n2_u + (eos_arr == 2).astype(np.float64)
    n3_tot = n3_u + (eos_arr >= 3).astype(np.float64)
    lam_tot = np.ones(vocab_size, dtype=np.float64)
    seen_tot = c_tot_u > 0
    lam_tot[seen_tot] = (d1 * n1_tot[seen_tot] + d2 * n2_tot[seen_tot] + d3 * n3_tot[seen_tot]) / c_tot_u[seen_tot]
    lam_tot = np.clip(lam_tot, 1e-6, 1.0)

    disc_eos = np.where(eos_arr == 0, 0.0, np.where(eos_arr == 1, d1, np.where(eos_arr == 2, d2, d3)))
    p_eos = np.full(vocab_size, p_cont_eos, dtype=np.float64)
    p_eos[seen_tot] = np.maximum(0.0, eos_f[seen_tot] - disc_eos[seen_tot]) / c_tot_u[seen_tot] + lam_tot[seen_tot] * p_cont_eos
    p_eos[0] = 0.0
    p_eos = np.clip(p_eos, 1e-12, 1.0)

    return {
        "keys": keys,
        "u": u,
        "v": v,
        "c": counts,
        "c_u": c_u,
        "c_tot_u": c_tot_u,
        "lam": lam,
        "p_uni": p_uni,
        "p_bi": p_bi,
        "p_eos": p_eos,
        "p_cont_eos": p_cont_eos,
        "discounts": (d1, d2, d3),
    }


def build_wordlm(
    lex_path: Path = LEX_OUT,
    out_path: Path = WORDLM_OUT,
    max_bigrams: int = 450000,
    min_count: int = 2,
    quant_step: float = 0.06,
    prose_boost: float = 3.0,
):
    t0 = time.time()
    lex = json.loads(Path(lex_path).read_text(encoding="utf-8"))
    words = lex["words"]
    vocab = ["<s>", "<NUM>"] + words
    V = len(vocab)
    assert V <= 65535, f"Vocab size {V} exceeds uint16 limit (65535)"
    word_to_wid = {w: i + 2 for i, w in enumerate(words)}

    # Lexicon prior distribution over 1..V-1 (matching LineLanguageModel: P_NUM + (1-P_NUM)*lex)
    lex_probs = np.zeros(V, dtype=np.float64)
    lex_probs[NUM_WID] = P_NUM_PRIOR
    raw_w = np.exp(np.asarray(lex["logp100"], dtype=np.float64) / 100.0)
    lex_probs[2:] = (1.0 - P_NUM_PRIOR) * (raw_w / raw_w.sum())

    ex_full, ex_runs, ex_counts = load_excluded_sets()
    print(f"Exclusion sets: {ex_counts} (unique lines={len(ex_full):,}, 4-word runs={len(ex_runs):,})", flush=True)

    bucket_a_parts = []  # Balanced prose, literature, news, conversational (NLTK + PenPal train)
    bucket_b_parts = []  # Modern encyclopedic prose (WikiText-103-raw)
    eos_a = np.zeros(V, dtype=np.int64)
    eos_b = np.zeros(V, dtype=np.int64)
    source_summary = []

    for name, lic, _w, lines, st in iter_clean_prose_corpora(ex_full, ex_runs, include_wikitext=True):
        t_c = time.time()
        k, c, eos_c = _encode_corpus_bigrams(lines, word_to_wid, V)
        n_bi = int(c.sum())
        n_eos = int(eos_c.sum())
        source_summary.append((name, lic, st["lines"], st["tokens"], st["excluded"], len(k), n_bi, n_eos))
        print(
            f"  {name:20s} | lines={st['lines']:8,d} | toks={st['tokens']:10,d} | excl={st['excluded']:4d} "
            f"| uniq_bi={len(k):9,d} | bi_toks={n_bi:10,d} | eos={n_eos:8,d} ({time.time() - t_c:.1f}s)",
            flush=True,
        )
        if name.startswith("wikitext"):
            bucket_b_parts.append((k, c))
            eos_b += eos_c
        else:
            bucket_a_parts.append((k, c))
            eos_a += eos_c

    keys_a, counts_a = _merge_sorted_counts(bucket_a_parts)
    keys_b, counts_b = _merge_sorted_counts(bucket_b_parts)
    print(
        f"\nMerged Bucket A (balanced/conv): {len(keys_a):,} unique bigrams ({int(counts_a.sum()):,} tokens, {int(eos_a.sum()):,} EOS)\n"
        f"Merged Bucket B (WikiText-103) : {len(keys_b):,} unique bigrams ({int(counts_b.sum()):,} tokens, {int(eos_b.sum()):,} EOS)",
        flush=True,
    )

    mkn_a = _fit_mkn(keys_a, counts_a, V, lex_probs, eos_a)
    mkn_b = _fit_mkn(keys_b, counts_b, V, lex_probs, eos_b) if len(keys_b) > 0 else None
    print(
        f"MKN discounts A: D1={mkn_a['discounts'][0]:.3f}, D2={mkn_a['discounts'][1]:.3f}, D3+={mkn_a['discounts'][2]:.3f}, "
        f"P_cont(</s>)={mkn_a['p_cont_eos']:.5f}"
    )
    if mkn_b is not None:
        print(
            f"MKN discounts B: D1={mkn_b['discounts'][0]:.3f}, D2={mkn_b['discounts'][1]:.3f}, D3+={mkn_b['discounts'][2]:.3f}, "
            f"P_cont(</s>)={mkn_b['p_cont_eos']:.5f}"
        )

    # Combine Bucket A and Bucket B via per-history Bayesian mixture:
    #   alpha_A(u) = (prose_boost * c_A(u)) / (prose_boost * c_A(u) + c_B(u))
    # Every row sums to 1.0 exactly while keeping sharp conditioning for domain-specific words!
    if mkn_b is None:
        all_keys = keys_a
        u = mkn_a["u"]
        v = mkn_a["v"]
        eff_c = counts_a.astype(np.float64)
        p_uni = mkn_a["p_uni"].copy()
        p_mix = mkn_a["p_bi"].copy()
        p_eos_mix = mkn_a["p_eos"].copy()
        lam_eff = mkn_a["lam"].copy()
    else:
        all_keys = np.union1d(keys_a, keys_b)
        u = (all_keys >> 16).astype(np.int32)
        v = (all_keys & 0xFFFF).astype(np.int32)

        # Look up positions in keys_a and keys_b via searchsorted
        ia = np.searchsorted(keys_a, all_keys)
        in_a = (ia < len(keys_a)) & (keys_a[np.minimum(ia, max(0, len(keys_a) - 1))] == all_keys)
        ib = np.searchsorted(keys_b, all_keys)
        in_b = (ib < len(keys_b)) & (keys_b[np.minimum(ib, max(0, len(keys_b) - 1))] == all_keys)

        ca_u = mkn_a["c_u"]
        cb_u = mkn_b["c_u"]
        denom_u = prose_boost * ca_u + cb_u
        alpha_u = np.where(denom_u > 0, (prose_boost * ca_u) / np.maximum(1e-9, denom_u), 0.5)
        # Keep BOS (u=0) balanced 60% everyday/balanced prose + 40% encyclopedic Wikipedia
        alpha_u[BOS_WID] = 0.60

        ca_tot = mkn_a["c_tot_u"]
        cb_tot = mkn_b["c_tot_u"]
        denom_tot = prose_boost * ca_tot + cb_tot
        alpha_eos = np.where(denom_tot > 0, (prose_boost * ca_tot) / np.maximum(1e-9, denom_tot), 0.5)
        p_eos_mix = alpha_eos * mkn_a["p_eos"] + (1.0 - alpha_eos) * mkn_b["p_eos"]
        p_eos_mix[0] = 0.0

        p_uni = 0.40 * mkn_a["p_uni"] + 0.55 * mkn_b["p_uni"] + 0.05 * lex_probs
        p_uni[0] = 0.0
        p_uni /= p_uni.sum()

        pa = np.where(in_a, mkn_a["p_bi"][np.minimum(ia, len(keys_a) - 1)], mkn_a["lam"][u] * mkn_a["p_uni"][v])
        pb = np.where(in_b, mkn_b["p_bi"][np.minimum(ib, len(keys_b) - 1)], mkn_b["lam"][u] * mkn_b["p_uni"][v])
        au = alpha_u[u]
        p_mix = au * pa + (1.0 - au) * pb

        ca = np.where(in_a, counts_a[np.minimum(ia, len(keys_a) - 1)], 0)
        cb = np.where(in_b, counts_b[np.minimum(ib, len(keys_b) - 1)], 0)
        raw_sum = ca + cb
        eff_c = prose_boost * ca + cb
        lam_eff = alpha_u * mkn_a["lam"] + (1.0 - alpha_u) * mkn_b["lam"]

        # Drop singleton noise (total raw count < min_count) before entropy ranking
        mask_mc = raw_sum >= min_count
        all_keys = all_keys[mask_mc]
        u = u[mask_mc]
        v = v[mask_mc]
        eff_c = eff_c[mask_mc]
        p_mix = p_mix[mask_mc]

    # Stolcke entropy pruning: rank by exact KL-divergence cross-entropy reduction
    # gain(u, v) = eff_c(u, v) * (log P_mix(v | u) - log(lam_eff(u) * P_uni(v)))
    backoff_p = np.maximum(1e-12, lam_eff[u] * p_uni[v])
    gain = eff_c * (np.log(np.maximum(1e-12, p_mix)) - np.log(backoff_p))
    pos_mask = gain > 0.0
    all_keys = all_keys[pos_mask]
    u = u[pos_mask]
    v = v[pos_mask]
    p_mix = p_mix[pos_mask]
    gain = gain[pos_mask]

    if len(all_keys) > max_bigrams:
        top_idx = np.argpartition(-gain, max_bigrams)[:max_bigrams]
        top_idx.sort()  # restores exact ascending (u, v) lexicographic order!
        all_keys = all_keys[top_idx]
        u = u[top_idx]
        v = v[top_idx]
        p_mix = p_mix[top_idx]
        gain = gain[top_idx]

    M = len(all_keys)
    print(f"\nKept {M:,} entropy-pruned bigrams (min gain={float(gain.min()):.3f} nats)", flush=True)

    # Recompute exact probability-conserving backoff weights over KEPT bigrams per row:
    #   bow_lin[u] = (1 - sum_{v in K(u)} P_mix(v|u)) / (1 - sum_{v in K(u)} P_uni(v))
    sum_p = np.bincount(u, weights=p_mix, minlength=V)
    sum_u = np.bincount(u, weights=p_uni[v], minlength=V)
    has_row = np.bincount(u, minlength=V) > 0
    bow_lin = np.ones(V, dtype=np.float64)
    bow_lin[has_row] = np.maximum(1e-6, 1.0 - sum_p[has_row]) / np.maximum(1e-6, 1.0 - sum_u[has_row])
    bow_lin = np.clip(bow_lin, 1e-6, 1.0)
    bow_log = np.log(bow_lin)  # strictly <= 0.0

    # Quantize to uint8 with float32 quant_step
    step_f32 = float(struct.unpack("<f", struct.pack("<f", quant_step))[0])

    def _quant(logp_arr: np.ndarray) -> np.ndarray:
        q = np.rint(-logp_arr / step_f32)
        return np.clip(q, 0, 255).astype(np.uint8)

    uni_log = np.full(V, -255.0 * step_f32, dtype=np.float64)
    uni_log[1:] = np.log(np.maximum(1e-12, p_uni[1:]))
    uni_q = _quant(uni_log)
    uni_q[0] = 255
    bow_q = _quant(bow_log)
    eos_log = np.full(V, -255.0 * step_f32, dtype=np.float64)
    eos_log[1:] = np.log(np.maximum(1e-12, p_eos_mix[1:]))
    eos_q = _quant(eos_log)
    eos_q[0] = 255
    bi_q = _quant(np.log(np.maximum(1e-12, p_mix)))

    # Build CSR rowPtr (uint32[V+1]) and colWid (uint16[M], strictly ascending per row!)
    row_counts = np.bincount(u, minlength=V).astype(np.uint32)
    row_ptr = np.zeros(V + 1, dtype=np.uint32)
    np.cumsum(row_counts, out=row_ptr[1:])
    col_wid = v.astype(np.uint16)

    # Sanity-check strict ascending order inside every CSR row
    if M > 1:
        same_row = u[1:] == u[:-1]
        assert np.all(col_wid[1:][same_row] > col_wid[:-1][same_row]), "colWid is not strictly ascending per row!"

    vocab_bytes = "\n".join(vocab).encode("utf-8")
    pad_len = (4 - ((24 + 3 * V) % 4)) % 4

    header = struct.pack("<8sIIfI", MAGIC, V, M, step_f32, len(vocab_bytes))
    blob = (
        header
        + uni_q.tobytes()
        + bow_q.tobytes()
        + eos_q.tobytes()
        + (b"\x00" * pad_len)
        + row_ptr.astype("<u4").tobytes()
        + col_wid.astype("<u2").tobytes()
        + bi_q.tobytes()
        + vocab_bytes
    )

    out_path = Path(out_path)
    out_path.write_bytes(blob)
    raw_mb = len(blob) / (1024 * 1024)
    ram_mb = (len(blob) - len(vocab_bytes)) / (1024 * 1024)
    print(
        f"\nWrote {out_path} ({MAGIC.decode()}, {raw_mb:.2f} MB raw, {ram_mb:.2f} MB worker typed-array RAM after vocab GC, "
        f"vocab={V:,}, bigrams={M:,}, step={step_f32:.4f}) in {time.time() - t0:.1f}s"
    )
    print(
        f"Quantization stats: uni_log min={uni_log[1:].min():.2f} (maxQ={int(uni_q[1:].max())}), "
        f"bow_log min={bow_log.min():.2f} (maxQ={int(bow_q.max())}), "
        f"eos_log min={eos_log[1:].min():.2f} max={eos_log[1:].max():.2f} (maxQ={int(eos_q[1:].max())}), "
        f"bi_log min={np.log(p_mix).min():.2f} (maxQ={int(bi_q.max())})"
    )

    # Diagnostic bigram probability probes
    def _probe(w1: str, w2: str) -> tuple[float, bool]:
        u_id = BOS_WID if w1 == "<s>" else (NUM_WID if w1 == "<NUM>" else word_to_wid.get(w1, -1))
        v_id = NUM_WID if w2 == "<NUM>" else word_to_wid.get(w2, -1)
        if u_id < 0 or v_id < 1:
            return -99.0, False
        lo, hi = int(row_ptr[u_id]), int(row_ptr[u_id + 1]) - 1
        while lo <= hi:
            mid = (lo + hi) >> 1
            cw = int(col_wid[mid])
            if cw == v_id:
                return -step_f32 * int(bi_q[mid]), True
            if cw < v_id:
                lo = mid + 1
            else:
                hi = mid - 1
        return -step_f32 * (int(bow_q[u_id]) + int(uni_q[v_id])), False

    print("\nDiagnostic bigram probes (hit=in CSR vs backoff):")
    for a, b in (
        ("<s>", "the"), ("<s>", "i"), ("<s>", "we"), ("in", "the"), ("of", "the"),
        ("coffee", "shop"), ("front", "door"), ("ten", "minutes"), ("don't", "know"),
        ("don't", "forget"), ("i'm", "not"), ("page", "<NUM>"), ("chapter", "<NUM>"),
        ("room", "<NUM>"), ("flight", "<NUM>"), ("<NUM>", "dollars"), ("<NUM>", "pm"),
        ("<NUM>", "am"), ("the", "the"), ("of", "of"),
    ):
        lp, hit = _probe(a, b)
        lp_u = -step_f32 * int(uni_q[NUM_WID if b == "<NUM>" else word_to_wid[b]])
        print(f"  P({b:8s} | {a:8s}) = {math.exp(lp):8.5f} (logP={lp:6.2f}, uni={lp_u:6.2f}, lift={lp - lp_u:+6.2f}) {'HIT' if hit else 'BO'}")

    print("\nDiagnostic EOS probes P(</s> | last_word):")
    for w in ("the", "of", "a", "an", "to", "my", "their", "and", "with", "in", "out", "here", "now", "today", "home", "again", "too", "pm", "dollars", "<NUM>"):
        wid = NUM_WID if w == "<NUM>" else word_to_wid[w]
        lp_e = -step_f32 * int(eos_q[wid])
        print(f"  P(</s> | {w:8s}) = {math.exp(lp_e):8.5f} (logP={lp_e:6.2f}, q={int(eos_q[wid]):3d})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lex", default=str(LEX_OUT))
    ap.add_argument("--out", default=str(WORDLM_OUT))
    ap.add_argument("--max-bigrams", type=int, default=450000)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--step", type=float, default=0.06)
    ap.add_argument("--prose-boost", type=float, default=3.0)
    a = ap.parse_args()
    build_wordlm(Path(a.lex), Path(a.out), a.max_bigrams, a.min_count, a.step, a.prose_boost)


if __name__ == "__main__":
    main()
