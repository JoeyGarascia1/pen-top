#!/usr/bin/env python3
"""
Honest dev-only decoder hyperparameter tuner for PenTop v6-Stereo AND PenTop v4r-Mono (CPU onnxruntime).

Strictly tunes on `split="dev"` (writers 150-159 + PenPal dev style; NEVER touches `split="test"` during tuning!).
Supports:
  - Stereo (default): `models/pentop-v4-stereo.onnx`, `--sim sim_stereo_v6`, views (`stereo-std`, `stereo-wild`, `motion`)
  - Mono (`--mono`) : `models/pentop-ctc.onnx`, `plug_v4r`, views (`planted`, `planted-wild`, `motion`)

Optimizes realistic English accuracy across:
  - `penpal`            (45% weight — grammatical written English sentences, contractions, numbers)
  - `everyday_stitched` (30% weight — real English words stitched from held-out dev writers)
  - `oov_digits`        (25% weight — clean synthetic OOV proper names + 1-6 digit numbers in English context)
subject to explicit OOV/digit & sanity guardrails:
  - mean `oov_digits` beam CER <= mean `oov_digits` greedy CER
  - `std`/`planted` `new_phrases` beam CER <= greedy CER + 2.0% (prevents runaway LM hallucination without
    lobotomizing `floor -> 0.90` just to fit BRUSH random gibberish!)

Also recalibrates `minScorePerChar` on dev real-English lines (`penpal`, `everyday_stitched`, `oov_digits`)
and writes the winning `"decoder"` + `"minScorePerChar"` into the target meta JSON.

Usage:
  python3 ml/tune_stereo_decoder.py                     # tune stereo on split='dev' (sim_stereo_v6)
  python3 ml/tune_stereo_decoder.py --mono              # tune mono v4r on split='dev' (plug_v4r)
  python3 ml/tune_stereo_decoder.py --eval-test         # read-only BEFORE vs AFTER on dev AND sealed test
  python3 ml/tune_stereo_decoder.py --mono --eval-test  # read-only mono BEFORE vs AFTER on dev AND sealed test
"""
import argparse
import importlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import evalkit  # noqa: E402
from beam_search import DEFAULTS, WordLexicon, beam_nbest, compute_cer_wer, levenshtein  # noqa: E402
from model import greedy_ctc_decode  # noqa: E402
from train_v2 import stitch_english_sentence_from_writer_chars  # noqa: E402

ALL_SLICES = ("penpal", "everyday_stitched", "oov_digits", "new_phrases", "seen_phrases")
TUNE_SLICES = ("penpal", "everyday_stitched", "oov_digits")
TUNE_WEIGHTS = {"penpal": 0.50, "everyday_stitched": 0.20, "oov_digits": 0.30}
PARAM_KEYS = (
    "temperature",
    "alpha",
    "beta",
    "gamma",
    "wordShare",
    "floor",
    "bigramWeight",
    "eosWeight",
    "entropyGateMin",
    "entropyRef",
)

# Disjoint truly-OOV proper names & 1-6 digit numbers for dev (writers 150-159) vs sealed test (writers 160-169).
# Every name verified absent from BOTH old 35k and new 30k lexicons, and disjoint from PERSONAL_FT_PROMPTS.
DEV_OOV_NAMES = (
    "katarina", "dinesh", "zaynab", "tomasz", "maren", "farah",
    "kenji", "mateo", "ananya", "henrik", "soraya", "sedona",
    "duluth", "fargo", "provo", "tacoma", "spokane", "boise",
)
DEV_NUMBERS = (
    "42", "18", "307", "4729", "63", "2048", "915", "140",
    "7", "512", "894", "29", "650", "1984", "36", "74", "8205", "11",
)
DEV_TEMPLATES = (
    "meet {name} at gate {num}",
    "room {num} for {name}",
    "page {num} by {name}",
    "call {name} at {num}",
    "order {num} from {name}",
    "flight {num} to {name}",
    "send {num} files to {name}",
    "check box {num} with {name}",
    "visit {name} on day {num}",
    "pay {name} {num} dollars",
    "chapter {num} near {name}",
    "{name} left at {num} pm",
)

TEST_OOV_NAMES = (
    "soren", "yusuf", "keiko", "mikkel", "nadia", "tessa",
    "brennan", "topeka", "laredo", "yakima", "kroger", "idris",
    "kael", "talia",
)
TEST_NUMBERS = (
    "54", "27", "619", "3914", "82", "1740", "408", "265",
    "5", "930", "716", "44", "580", "2019", "91", "16", "6342", "88",
)
TEST_TEMPLATES = (
    "find {name} near gate {num}",
    "desk {num} for {name}",
    "line {num} by {name}",
    "text {name} at {num}",
    "code {num} from {name}",
    "train {num} to {name}",
    "pack {num} items for {name}",
    "open file {num} with {name}",
    "drive to {name} in {num} min",
    "owe {name} {num} dollars",
    "part {num} in {name}",
    "{name} came at {num} am",
)


def build_oov_digits_slice(split: str = "dev", count: int = 120):
    """Build a deterministic synthetic OOV-names + 1-6 digit numbers slice from held-out writer chars."""
    v2 = torch.load(ROOT / "ml/data/v2_dataset.pt", weights_only=False)
    ids = range(150, 160) if split == "dev" else range(160, 170)
    bank = {w: b for w, b in v2["val_chars_by_writer"].items() if w in ids and len(b) >= 24}
    writers = sorted(bank)
    names = DEV_OOV_NAMES if split == "dev" else TEST_OOV_NAMES
    nums = DEV_NUMBERS if split == "dev" else TEST_NUMBERS
    tmpls = DEV_TEMPLATES if split == "dev" else TEST_TEMPLATES
    rng = np.random.default_rng(701 if split == "dev" else 902)

    out = []
    idx = 0
    while len(out) < count and idx < count * 5:
        w = writers[idx % len(writers)]
        name = names[idx % len(names)]
        num = nums[(idx * 5 + 3) % len(nums)]
        tmpl = tmpls[(idx * 3 + 1) % len(tmpls)]
        phrase = tmpl.format(name=name, num=num)
        idx += 1
        if len(phrase) > 34:
            continue
        draw, text = stitch_english_sentence_from_writer_chars(phrase.split(), bank[w], rng)
        if draw is not None and text == phrase:
            out.append((w, text, draw.astype(np.float16)))
    return out


def get_views(mono: bool, sim_name: str):
    """Return `(view_name, eval_fn)` pairs for the 3 realistic views (std, wild, motion)."""
    if mono:
        mod = importlib.import_module("plug_v4r")
        return [
            ("planted", lambda draw, seed: mod.eval_sample(draw, seed, hand="planted", wild=False)),
            ("planted-wild", lambda draw, seed: mod.eval_sample(draw, seed, hand="planted", wild=True)),
            ("motion", lambda draw, seed: mod.eval_sample(draw, seed, opt=dict(motion=mod.MOTION, drift=mod.DRIFT))),
        ]
    mod = importlib.import_module(sim_name)
    if hasattr(mod, "MOTION") and hasattr(mod, "MIX") and hasattr(mod, "DRIFT"):
        mot_opt = dict(mod.MIX, motion=mod.MOTION, drift=mod.DRIFT)
        return [
            ("stereo-std", lambda draw, seed: mod.eval_sample(draw, seed, wild=False)),
            ("stereo-wild", lambda draw, seed: mod.eval_sample(draw, seed, wild=True)),
            ("motion", lambda draw, seed: mod.eval_sample(draw, seed, wild=False, opt=mot_opt)),
        ]
    return [
        ("stereo-std", lambda draw, seed: mod.eval_sample(draw, seed, wild=False)),
        ("stereo-wild", lambda draw, seed: mod.eval_sample(draw, seed, wild=True)),
    ]


def cache_split_logprobs(
    onnx_path: Path,
    split: str = "dev",
    mono: bool = False,
    sim_name: str = "sim_stereo_v6",
    threads: int = 4,
    slices=ALL_SLICES,
) -> tuple[list[str], dict]:
    """Load `split` ('dev' or 'test') and cache CPU ONNX log-probabilities across all views and slices."""
    views = get_views(mono, sim_name)
    sets = evalkit.load_sets(split)
    if "oov_digits" in slices:
        sets["oov_digits"] = build_oov_digits_slice(split=split, count=120)

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    lps = {}
    for vname, fn in views:
        for sname in slices:
            out = []
            for i, (_, text, draw) in enumerate(sets[sname]):
                feat = fn(draw, 9000 + i)
                if feat is None:
                    continue
                x = feat[None, :, :].astype(np.float32)
                lp = sess.run(["log_probs"], {"features": x})[0][0, : (len(feat) + 1) // 2]
                out.append((text, lp))
            lps[(vname, sname)] = out
    return [v for v, _ in views], lps


# Global worker state (populated via initializer to avoid re-pickling log-probs per task)
_W_LPS = None
_W_VIEWS = None
_W_LX = None


def _init_worker(lps, view_names, lex_path, wordlm_path):
    global _W_LPS, _W_VIEWS, _W_LX
    _W_LPS = lps
    _W_VIEWS = view_names
    _W_LX = WordLexicon(Path(lex_path), wordlm_path=wordlm_path)


def _eval_worker(task):
    cfg, width = task
    run_cfg = {**cfg, "width": width}
    metrics = {}
    for view in _W_VIEWS:
        for name in TUNE_SLICES:
            rows = _W_LPS[(view, name)]
            refs = [t for t, _ in rows]
            hyps = [beam_nbest(lp, _W_LX, **run_cfg)[0][1] for _, lp in rows]
            cer, wer = compute_cer_wer(refs, hyps)
            metrics[f"{view}/{name}"] = (cer, wer)
    slice_means = {
        name: float(np.mean([metrics[f"{v}/{name}"][0] for v in _W_VIEWS]))
        for name in TUNE_SLICES
    }
    weighted_cer = sum(TUNE_WEIGHTS[n] * slice_means[n] for n in TUNE_WEIGHTS)
    return {
        "cfg": cfg,
        "metrics": metrics,
        "slice_means": slice_means,
        "weighted_cer": weighted_cer,
    }


def eval_full(view_names: list[str], lps: dict, lx: WordLexicon | None, cfg: dict | None = None, slices=ALL_SLICES) -> dict:
    """Evaluate Greedy (lx is None) or Beam (with cfg) on every (view, slice)."""
    res = {}
    for view in view_names:
        for name in slices:
            rows = lps[(view, name)]
            refs = [t for t, _ in rows]
            if lx is None:
                hyps = [greedy_ctc_decode(lp) for _, lp in rows]
            else:
                hyps = [beam_nbest(lp, lx, **(cfg or {}))[0][1] for _, lp in rows]
            cer, wer = compute_cer_wer(refs, hyps)
            res[f"{view}/{name}"] = (round(cer, 2), round(wer, 2))
    for name in slices:
        res[f"mean/{name}_cer"] = round(float(np.mean([res[f"{v}/{name}"][0] for v in view_names])), 2)
        res[f"mean/{name}_wer"] = round(float(np.mean([res[f"{v}/{name}"][1] for v in view_names])), 2)
    res["weighted_cer"] = round(sum(TUNE_WEIGHTS[n] * res[f"mean/{n}_cer"] for n in TUNE_WEIGHTS), 2)
    res["weighted_wer"] = round(sum(TUNE_WEIGHTS[n] * res[f"mean/{n}_wer"] for n in TUNE_WEIGHTS), 2)
    return res


def format_report(title: str, view_names: list[str], greedy: dict, beam: dict, slices=ALL_SLICES) -> str:
    lines = [f"\n=== {title} ==="]
    for view in view_names:
        lines.append(f"  [{view}]")
        for name in slices:
            gc, gw = greedy[f"{view}/{name}"]
            bc, bw = beam[f"{view}/{name}"]
            lines.append(
                f"    {name:18s}: Greedy {gc:5.2f}/{gw:5.2f}  |  Beam {bc:5.2f}/{bw:5.2f}  "
                f"(dCER {bc - gc:+6.2f}, dWER {bw - gw:+6.2f})"
            )
    lines.append("  [Mean across views]")
    for name in slices:
        gc, gw = greedy[f"mean/{name}_cer"], greedy[f"mean/{name}_wer"]
        bc, bw = beam[f"mean/{name}_cer"], beam[f"mean/{name}_wer"]
        lines.append(
            f"    {name:18s}: Greedy {gc:5.2f}/{gw:5.2f}  |  Beam {bc:5.2f}/{bw:5.2f}  "
            f"(dCER {bc - gc:+6.2f}, dWER {bw - gw:+6.2f})"
        )
    lines.append(
        f"  HONEST ENGLISH SCORE (50% penpal + 20% everyday + 30% oov_digits): "
        f"Greedy {greedy['weighted_cer']:5.2f}/{greedy['weighted_wer']:5.2f}  |  "
        f"Beam {beam['weighted_cer']:5.2f}/{beam['weighted_wer']:5.2f}  "
        f"(dCER {beam['weighted_cer'] - greedy['weighted_cer']:+6.2f}, dWER {beam['weighted_wer'] - greedy['weighted_wer']:+6.2f})"
    )
    return "\n".join(lines)


def calibrate_min_score_per_char(view_names: list[str], lps: dict, lx: WordLexicon, cfg: dict) -> tuple[float, dict]:
    """
    Calibrate `minScorePerChar` strictly on dev real-English lines (`penpal`, `everyday_stitched`, `oov_digits`):
    choose highest threshold (step 0.05) with good-line (CER <= 10%) false-alarm rate <= 6.0%.
    """
    pts = []
    for view in view_names:
        for name in ("penpal", "everyday_stitched", "oov_digits"):
            for ref, lp in lps[(view, name)]:
                score, hyp = beam_nbest(lp, lx, **cfg)[0]
                if not hyp:
                    continue
                spc = score / max(1, len(hyp))
                r_c = " ".join(ref.lower().strip().split())
                h_c = " ".join(hyp.lower().strip().split())
                cer = 100.0 * levenshtein(r_c, h_c) / max(1, len(r_c))
                pts.append((spc, cer))
    good = [s for s, c in pts if c <= 10.0]
    bad20 = [s for s, c in pts if c > 20.0]
    bad40 = [s for s, c in pts if c > 40.0]
    best_thr = -0.50
    best_stats = {}
    for k in range(-30, 31):
        thr = round(k * 0.05, 2)
        fpr = sum(s < thr for s in good) / max(1, len(good))
        rec20 = sum(s < thr for s in bad20) / max(1, len(bad20))
        rec40 = sum(s < thr for s in bad40) / max(1, len(bad40))
        if fpr <= 0.06:
            best_thr = thr
            best_stats = {
                "n": len(pts),
                "n_good": len(good),
                "n_bad20": len(bad20),
                "n_bad40": len(bad40),
                "fpr_good_pct": round(100.0 * fpr, 1),
                "recall_gt20_pct": round(100.0 * rec20, 1),
                "recall_gt40_pct": round(100.0 * rec40, 1),
            }
    return best_thr, best_stats


def run_eval_compare(args):
    """Read-only BEFORE vs AFTER comparison on BOTH split='dev' and sealed split='test'."""
    if not args.before_dir:
        raise SystemExit("--before-dir PATH is required with --eval-test")
    before_dir = Path(args.before_dir)
    mode_tag = "MONO (v4r)" if args.mono else f"STEREO ({args.sim})"
    old_meta = json.loads((before_dir / ("pentop-ctc-meta.json" if args.mono else "pentop-v4-stereo-meta.json")).read_text())
    new_meta = json.loads(Path(args.meta).read_text())
    old_cfg = old_meta.get("decoder", {})
    new_cfg = new_meta.get("decoder", {})

    lx_old = WordLexicon(before_dir / "lexicon-50k.json", lm_path=before_dir / "charlm.json", wordlm_path=False, use_num=False)
    lx_new = WordLexicon(Path(args.lex))

    print(f"=== BEFORE vs AFTER Comparison [{mode_tag}] ===")
    print(f"BEFORE decoder: {json.dumps(old_cfg)} (old 35k lexicon, no <NUM>, no wordlm)")
    print(f"AFTER  decoder: {json.dumps(new_cfg)} (new 30k prose lexicon, <NUM>, wordlm={lx_new.bigram_size:,} bigrams)")

    for split in ("dev", "test"):
        t0 = time.time()
        view_names, lps = cache_split_logprobs(Path(args.onnx), split=split, mono=args.mono, sim_name=args.sim)
        print(f"\n--- Split: {split.upper()} (cached in {time.time() - t0:.1f}s) ---", flush=True)
        greedy = eval_full(view_names, lps, None)
        before = eval_full(view_names, lps, lx_old, old_cfg)
        after = eval_full(view_names, lps, lx_new, new_cfg)
        print(format_report(f"{split.upper()} BEFORE", view_names, greedy, before), flush=True)
        print(format_report(f"{split.upper()} AFTER", view_names, greedy, after), flush=True)
        print(
            f"\n>>> {split.upper()} DELTA (AFTER - BEFORE): "
            f"penpal {after['mean/penpal_cer'] - before['mean/penpal_cer']:+5.2f} CER / {after['mean/penpal_wer'] - before['mean/penpal_wer']:+5.2f} WER | "
            f"everyday {after['mean/everyday_stitched_cer'] - before['mean/everyday_stitched_cer']:+5.2f} CER / {after['mean/everyday_stitched_wer'] - before['mean/everyday_stitched_wer']:+5.2f} WER | "
            f"oov_digits {after['mean/oov_digits_cer'] - before['mean/oov_digits_cer']:+5.2f} CER / {after['mean/oov_digits_wer'] - before['mean/oov_digits_wer']:+5.2f} WER | "
            f"new_phrases {after['mean/new_phrases_cer'] - before['mean/new_phrases_cer']:+5.2f} CER | "
            f"WEIGHTED {after['weighted_cer'] - before['weighted_cer']:+5.2f} CER / {after['weighted_wer'] - before['weighted_wer']:+5.2f} WER",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mono", action="store_true", help="tune mono v4r (models/pentop-ctc.onnx + plug_v4r)")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--lex", default=str(ROOT / "models/lexicon-50k.json"))
    ap.add_argument("--sim", default="sim_stereo_v6", help="stereo simulator module (default: sim_stereo_v6)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--rounds", type=int, default=2, help="coordinate-descent refinement rounds per seed")
    ap.add_argument("--dry-run", action="store_true", help="do not modify meta JSON")
    ap.add_argument("--eval-test", action="store_true", help="run read-only BEFORE vs AFTER on dev and sealed test")
    ap.add_argument("--before-dir", default=None, help="directory with baseline models/*.json for --eval-test")
    args = ap.parse_args()

    if args.onnx is None:
        args.onnx = str(ROOT / ("models/pentop-ctc.onnx" if args.mono else "models/pentop-v4-stereo.onnx"))
    if args.meta is None:
        args.meta = str(ROOT / ("models/pentop-ctc-meta.json" if args.mono else "models/pentop-v4-stereo-meta.json"))

    if args.eval_test:
        run_eval_compare(args)
        return

    onnx_path = Path(args.onnx)
    meta_path = Path(args.meta)
    lex_path = Path(args.lex)
    wordlm_path = lex_path.parent / "wordlm.bin"
    mode_tag = "MONO (v4r / plug_v4r)" if args.mono else f"STEREO ({args.sim})"

    t0 = time.time()
    print(f"Caching CPU ONNX dev log-probs (strictly split='dev', mode={mode_tag})...", flush=True)
    view_names, lps = cache_split_logprobs(onnx_path, split="dev", mono=args.mono, sim_name=args.sim)
    n_lines = sum(len(v) for v in lps.values())
    print(f"Cached {n_lines} dev lines across {len(view_names)} views x {len(ALL_SLICES)} slices in {time.time() - t0:.1f}s", flush=True)

    lx = WordLexicon(lex_path, wordlm_path=wordlm_path if wordlm_path.exists() else False)
    print(f"Loaded lexicon + wordlm ({lx.bigram_size:,} bigrams)", flush=True)

    greedy = eval_full(view_names, lps, None)
    meta_cur = json.loads(meta_path.read_text(encoding="utf-8"))
    cur_beam = eval_full(view_names, lps, lx, meta_cur.get("decoder", {}))
    print(format_report(f"DEV BASELINE ({mode_tag})", view_names, greedy, cur_beam), flush=True)

    greedy_oov_mean = greedy["mean/oov_digits_cer"]
    first_view = view_names[0]
    greedy_std_new = greedy[f"{first_view}/new_phrases"][0]
    new_phrases_cap = greedy_std_new + (2.5 if args.mono else 2.0)
    print(
        f"\nExplicit Dev Gates: mean(oov_digits) <= {greedy_oov_mean:.2f}% CER "
        f"AND {first_view}/new_phrases <= {new_phrases_cap:.2f}% CER (greedy={greedy_std_new:.2f}%)",
        flush=True,
    )

    grids = {
        "temperature": [1.0, 1.05, 1.1, 1.15, 1.25],
        "alpha": [0.45, 0.55, 0.62, 0.70, 0.80, 0.90],
        "beta": [0.0, 0.2, 0.4, 0.6, 0.8],
        "gamma": [1.2, 1.4, 1.5, 1.65, 1.8, 2.0],
        "wordShare": [0.45, 0.60, 0.72, 0.82, 0.88],
        "floor": [0.10, 0.25, 0.45, 0.65, 0.80, 0.85],
        "bigramWeight": [0.0, 0.30, 0.45, 0.60, 0.75, 0.90],
        "eosWeight": [0.0, 0.15, 0.35, 0.55, 0.80],
        "entropyGateMin": [0.65, 0.80, 0.85, 0.90, 1.0],
        "entropyRef": [0.50, 0.75, 1.0],
    }

    seeds = [
        dict(temperature=1.15, alpha=0.62, beta=0.0, gamma=1.5, wordShare=0.82, floor=0.45, bigramWeight=0.60, eosWeight=0.35, entropyGateMin=0.85, entropyRef=1.0),
        dict(temperature=1.05, alpha=0.55, beta=0.0, gamma=1.5, wordShare=0.82, floor=0.25, bigramWeight=0.75, eosWeight=0.35, entropyGateMin=1.0, entropyRef=0.75),
    ]

    def objective(r):
        oov_c = r["slice_means"]["oov_digits"]
        pen = 20.0 * (oov_c - greedy_oov_mean) if oov_c > greedy_oov_mean + 1e-9 else 0.0
        return r["weighted_cer"] + pen

    tune_lps = {(v, n): lps[(v, n)] for v in view_names for n in TUNE_SLICES}
    seen_cache: dict[tuple, dict] = {}

    def key_of(cfg: dict) -> tuple:
        return tuple(cfg[k] for k in PARAM_KEYS)

    def eval_batch(pool, cfgs: list[dict], width: int = 32) -> list[dict]:
        todo = []
        todo_keys = set()
        for c in cfgs:
            k = (width, key_of(c))
            if k not in seen_cache and k not in todo_keys:
                todo.append((c, width))
                todo_keys.add(k)
        if todo:
            for r in pool.map(_eval_worker, todo):
                seen_cache[(width, key_of(r["cfg"]))] = r
        return [seen_cache[(width, key_of(c))] for c in cfgs]

    t_sweep = time.time()
    print(f"\nSweeping {len(PARAM_KEYS)} parameters across {args.workers} CPU workers (coarse width=32 -> exact width=48 finalists)...", flush=True)
    wlm_arg = str(wordlm_path) if wordlm_path.exists() else False
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(tune_lps, view_names, str(lex_path), wlm_arg)) as pool:
        for si, seed in enumerate(seeds):
            cur = eval_batch(pool, [seed], width=32)[0]
            for rd in range(args.rounds):
                improved = False
                for p in ("bigramWeight", "eosWeight", "wordShare", "floor", "alpha", "beta", "gamma", "temperature", "entropyGateMin", "entropyRef"):
                    cands = [{**cur["cfg"], p: v} for v in grids[p]]
                    for r in eval_batch(pool, cands, width=32):
                        d = objective(r) - objective(cur)
                        if d < -1e-4 or (
                            abs(d) <= 1e-4
                            and (r["slice_means"]["oov_digits"], abs(r["cfg"]["beta"]))
                            < (cur["slice_means"]["oov_digits"], abs(cur["cfg"]["beta"]))
                        ):
                            cur = r
                            improved = True
                sm = cur["slice_means"]
                print(
                    f"  Seed {si} rd {rd}: weighted={cur['weighted_cer']:.2f}% | "
                    f"penpal={sm['penpal']:.2f}% everyday={sm['everyday_stitched']:.2f}% "
                    f"oov_dig={sm['oov_digits']:.2f}% | "
                    f"T={cur['cfg']['temperature']} a={cur['cfg']['alpha']} b={cur['cfg']['beta']} g={cur['cfg']['gamma']} "
                    f"w={cur['cfg']['wordShare']} fl={cur['cfg']['floor']} bi={cur['cfg']['bigramWeight']} eos={cur['cfg']['eosWeight']} eg={cur['cfg']['entropyGateMin']}",
                    flush=True,
                )
                if not improved:
                    break

        # Re-evaluate top 16 unique candidates at EXACT full beam width=48
        coarse_res = [r for (w, _), r in seen_cache.items() if w == 32]
        coarse_res.sort(key=objective)
        finalist_cfgs = [r["cfg"] for r in coarse_res[:16]]
        exact_res = eval_batch(pool, finalist_cfgs, width=48)

    # Check exact new_phrases sanity gate on finalists in main process (only 88 lines x 16 configs = ~2s!)
    std_new_rows = lps[(first_view, "new_phrases")]
    std_new_refs = [t for t, _ in std_new_rows]
    for r in exact_res:
        hyps = [beam_nbest(lp, lx, **r["cfg"])[0][1] for _, lp in std_new_rows]
        r["std_new_cer"] = compute_cer_wer(std_new_refs, hyps)[0]

    passed = [
        r for r in exact_res
        if r["slice_means"]["oov_digits"] <= greedy_oov_mean + 1e-9
        and r["std_new_cer"] <= new_phrases_cap + 1e-9
    ]
    if not passed:
        print("WARNING: No finalist met both strict gates; falling back to lowest penalized objective.", flush=True)
        passed = sorted(exact_res, key=objective)
    else:
        passed.sort(key=lambda r: (round(r["weighted_cer"], 4), r["slice_means"]["oov_digits"], abs(r["cfg"]["beta"])))

    winner = passed[0]
    win_cfg = {k: winner["cfg"][k] for k in PARAM_KEYS}
    print(f"\nEvaluated {len(coarse_res)} coarse + {len(exact_res)} exact width=48 finalists ({len(passed)} passed gates) in {time.time() - t_sweep:.1f}s")
    print(f"Winning {mode_tag} decoder profile:")
    print(json.dumps(win_cfg, indent=2))

    tuned_beam = eval_full(view_names, lps, lx, win_cfg)
    print(format_report(f"DEV AFTER ({mode_tag} + 30k Prose Lexicon + <NUM> + Word Bigram LM)", view_names, greedy, tuned_beam), flush=True)

    new_min_spc, spc_stats = calibrate_min_score_per_char(view_names, lps, lx, win_cfg)
    print(f"\nRecalibrated dev minScorePerChar: {new_min_spc:.2f} (stats={spc_stats})", flush=True)

    if not args.dry_run:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["decoder"] = win_cfg
        meta["minScorePerChar"] = new_min_spc
        if not args.mono and isinstance(meta.get("both"), dict):
            meta["both"] = {
                **meta["both"],
                "temperature": win_cfg["temperature"],
                "alpha": round(max(0.45, win_cfg["alpha"] * 0.9), 2),
                "beta": 0,
                "gamma": win_cfg["gamma"],
                "wordShare": win_cfg["wordShare"],
                "floor": win_cfg["floor"],
                "bigramWeight": win_cfg["bigramWeight"],
                "eosWeight": win_cfg["eosWeight"],
                "entropyGateMin": win_cfg["entropyGateMin"],
                "entropyRef": win_cfg["entropyRef"],
                "minScorePerChar": round(new_min_spc - 0.05, 2),
            }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote winning 'decoder' + 'minScorePerChar' into {meta_path}", flush=True)


if __name__ == "__main__":
    main()
