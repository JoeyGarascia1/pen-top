#!/usr/bin/env python3
"""
Dev-only decoder hyperparameter tuner for PenTop v4-Stereo (CPU onnxruntime only).

Loads models/pentop-v4-stereo.onnx + evalkit.load_sets("dev") (writers 150-159 + PenPal dev style;
NEVER touches split="test"), caches ONNX log-probabilities once in memory, sweeps
(temperature, alpha, beta, gamma, wordShare, floor, entropyGateMin, entropyRef) to minimize
mean unseen CER across stereo-std and stereo-wild subject to:
    dev/stereo-std/new_phrases beam CER <= greedy CER
and writes the winning "decoder" profile into models/pentop-v4-stereo-meta.json.

Usage:
  python3 ml/tune_stereo_decoder.py
  python3 ml/tune_stereo_decoder.py --dry-run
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
import evalkit  # noqa: E402
import sim_stereo  # noqa: E402
from beam_search import DEFAULTS, WordLexicon, beam_nbest, compute_cer_wer  # noqa: E402
from model import greedy_ctc_decode  # noqa: E402

ALL_SLICES = ("new_phrases", "everyday_stitched", "penpal", "seen_phrases")
UNSEEN_SLICES = ("new_phrases", "everyday_stitched", "penpal")
VIEWS = (("stereo-std", False), ("stereo-wild", True))
PARAM_KEYS = ("temperature", "alpha", "beta", "gamma", "wordShare", "floor", "entropyGateMin", "entropyRef")

# Global worker state (populated via initializer to avoid re-pickling log-probs per task)
_W_LPS = None
_W_LX = None


def _init_worker(lps, lex_path):
    global _W_LPS, _W_LX
    _W_LPS = lps
    _W_LX = WordLexicon(Path(lex_path))


def _eval_unseen_worker(cfg: dict):
    metrics = {}
    for view, _ in VIEWS:
        for name in UNSEEN_SLICES:
            rows = _W_LPS[(view, name)]
            refs = [t for t, _ in rows]
            hyps = [beam_nbest(lp, _W_LX, **cfg)[0][1] for _, lp in rows]
            cer, wer = compute_cer_wer(refs, hyps)
            metrics[f"{view}/{name}"] = (cer, wer)
    std_mean = float(np.mean([metrics[f"stereo-std/{n}"][0] for n in UNSEEN_SLICES]))
    wild_mean = float(np.mean([metrics[f"stereo-wild/{n}"][0] for n in UNSEEN_SLICES]))
    return {
        "cfg": cfg,
        "metrics": metrics,
        "std_mean": std_mean,
        "wild_mean": wild_mean,
        "mean_unseen": 0.5 * (std_mean + wild_mean),
    }


def cache_dev_logprobs(onnx_path: Path, threads: int = 4, sim_name: str = "sim_stereo") -> dict:
    """Strictly loads split='dev' and caches CPU ONNX log-probabilities across stereo-std & stereo-wild."""
    sim_mod = importlib.import_module(sim_name)
    sets = evalkit.load_sets("dev")
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    lps = {}
    for view, wild in VIEWS:
        for name in ALL_SLICES:
            out = []
            for i, (_, text, draw) in enumerate(sets[name]):
                feat = sim_mod.eval_sample(draw, 9000 + i, wild=wild)
                if feat is None:
                    continue
                x = feat[None, :, :].astype(np.float32)
                lp = sess.run(["log_probs"], {"features": x})[0][0, : (len(feat) + 1) // 2]
                out.append((text, lp))
            lps[(view, name)] = out
    return lps


def eval_full(lps: dict, lx: WordLexicon | None, cfg: dict | None = None) -> dict:
    """Evaluate Greedy (when lx is None) or Beam (with cfg) on all 8 dev slices."""
    res = {}
    for view, _ in VIEWS:
        for name in ALL_SLICES:
            rows = lps[(view, name)]
            refs = [t for t, _ in rows]
            if lx is None:
                hyps = [greedy_ctc_decode(lp) for _, lp in rows]
            else:
                hyps = [beam_nbest(lp, lx, **(cfg or {}))[0][1] for _, lp in rows]
            cer, wer = compute_cer_wer(refs, hyps)
            res[f"{view}/{name}"] = (round(cer, 2), round(wer, 2))
        res[f"{view}/unseen_mean"] = round(
            float(np.mean([res[f"{view}/{n}"][0] for n in UNSEEN_SLICES])), 2
        )
    res["mean_unseen"] = round(0.5 * (res["stereo-std/unseen_mean"] + res["stereo-wild/unseen_mean"]), 2)
    return res


def format_report(title: str, greedy: dict, beam: dict) -> str:
    lines = [f"\n=== {title} ==="]
    for view, _ in VIEWS:
        lines.append(f"  [{view}]")
        for name in ALL_SLICES:
            gc, gw = greedy[f"{view}/{name}"]
            bc, bw = beam[f"{view}/{name}"]
            lines.append(
                f"    {name:18s}: Greedy {gc:5.2f}/{gw:5.2f}  |  Beam {bc:5.2f}/{bw:5.2f}  (dCER {bc - gc:+5.2f}, dWER {bw - gw:+5.2f})"
            )
        gm = greedy[f"{view}/unseen_mean"]
        bm = beam[f"{view}/unseen_mean"]
        lines.append(f"    {'unseen_mean_cer':18s}: Greedy {gm:5.2f}        |  Beam {bm:5.2f}        (dCER {bm - gm:+5.2f})")
    lines.append(
        f"  OVERALL UNSEEN MEAN CER: Greedy {greedy['mean_unseen']:5.2f}  |  Beam {beam['mean_unseen']:5.2f}  "
        f"(dCER {beam['mean_unseen'] - greedy['mean_unseen']:+5.2f})"
    )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(ROOT / "models/pentop-v4-stereo.onnx"))
    ap.add_argument("--meta", default=str(ROOT / "models/pentop-v4-stereo-meta.json"))
    ap.add_argument("--lex", default=str(ROOT / "models/lexicon-50k.json"))
    ap.add_argument("--sim", default="sim_stereo", help="simulator module (sim_stereo or sim_stereo_v5)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--rounds", type=int, default=2, help="coordinate-descent refinement rounds per seed")
    ap.add_argument("--dry-run", action="store_true", help="do not modify pentop-v4-stereo-meta.json")
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    meta_path = Path(args.meta)
    lex_path = Path(args.lex)

    t0 = time.time()
    print(f"Caching CPU ONNX dev log-probs (strictly split='dev', sim={args.sim})...", flush=True)
    lps = cache_dev_logprobs(onnx_path, sim_name=args.sim)
    n_lines = sum(len(v) for v in lps.values())
    print(f"Cached {n_lines} dev lines across 8 slices in {time.time() - t0:.1f}s", flush=True)

    lx = WordLexicon(lex_path)
    greedy = eval_full(lps, None)
    greedy_std_new = greedy["stereo-std/new_phrases"][0]
    default_beam = eval_full(lps, lx, {})
    print(format_report("BEFORE (Scrubbed Lexicon + Default Mono Decoder)", greedy, default_beam), flush=True)
    print(f"\nExplicit Gate: dev/stereo-std/new_phrases beam CER MUST be <= {greedy_std_new:.2f}%", flush=True)

    # Search grid over all 8 decoder parameters
    grids = {
        "temperature": [1.0, 1.05, 1.1, 1.15, 1.25],
        "alpha": [0.30, 0.35, 0.40, 0.45, 0.50, 0.55],
        "beta": [-0.3, -0.15, 0.0, 0.15, 0.3],
        "gamma": [1.2, 1.4, 1.6, 1.8, 2.0],
        "wordShare": [0.50, 0.60, 0.65, 0.70, 0.80],
        "floor": [0.08, 0.50, 0.80, 0.90, 0.95, 0.97, 0.99],
        "entropyGateMin": [0.55, 0.70, 0.80, 0.85, 0.90, 1.0],
        "entropyRef": [0.50, 0.75, 1.0, 1.25],
    }

    # Diverse starting seeds (high-floor entropy-gated stereo seed + moderate-floor seed)
    seeds = [
        dict(temperature=1.1, alpha=0.45, beta=0.0, gamma=1.8, wordShare=0.65, floor=0.97, entropyGateMin=0.85, entropyRef=1.0),
        dict(temperature=1.25, alpha=0.35, beta=0.0, gamma=1.4, wordShare=0.75, floor=0.80, entropyGateMin=0.70, entropyRef=0.75),
    ]

    def objective(r):
        std_new = r["metrics"]["stereo-std/new_phrases"][0]
        pen = 25.0 * (std_new - greedy_std_new) if std_new > greedy_std_new + 1e-9 else 0.0
        return r["mean_unseen"] + pen

    # Strip seen_phrases from worker payload to speed up sweep
    unseen_lps = {(v, n): lps[(v, n)] for v, _ in VIEWS for n in UNSEEN_SLICES}
    seen_cache: dict[tuple, dict] = {}

    def key_of(cfg: dict) -> tuple:
        return tuple(cfg[k] for k in PARAM_KEYS)

    def eval_batch(pool, cfgs: list[dict]) -> list[dict]:
        todo = []
        todo_keys = set()
        for c in cfgs:
            k = key_of(c)
            if k not in seen_cache and k not in todo_keys:
                todo.append(c)
                todo_keys.add(k)
        if todo:
            for r in pool.map(_eval_unseen_worker, todo):
                seen_cache[key_of(r["cfg"])] = r
        return [seen_cache[key_of(c)] for c in cfgs]

    t_sweep = time.time()
    print(f"\nSweeping 8 parameters across {args.workers} CPU workers...", flush=True)
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(unseen_lps, str(lex_path))) as pool:
        for si, seed in enumerate(seeds):
            cur = eval_batch(pool, [seed])[0]
            for rd in range(args.rounds):
                improved = False
                for p in ("wordShare", "floor", "alpha", "gamma", "temperature", "entropyGateMin", "entropyRef", "beta"):
                    cands = [{**cur["cfg"], p: v} for v in grids[p]]
                    for r in eval_batch(pool, cands):
                        # Tie-break toward simpler beta=0 and lower stereo-wild/new_phrases
                        d = objective(r) - objective(cur)
                        if d < -1e-4 or (
                            abs(d) <= 1e-4
                            and (abs(r["cfg"]["beta"]), r["metrics"]["stereo-wild/new_phrases"][0])
                            < (abs(cur["cfg"]["beta"]), cur["metrics"]["stereo-wild/new_phrases"][0])
                        ):
                            cur = r
                            improved = True
                m = cur["metrics"]
                print(
                    f"  Seed {si} round {rd}: mean_unseen={cur['mean_unseen']:.2f}% "
                    f"std={cur['std_mean']:.2f}% ({m['stereo-std/new_phrases'][0]:.2f}/{m['stereo-std/everyday_stitched'][0]:.2f}/{m['stereo-std/penpal'][0]:.2f}) "
                    f"wild={cur['wild_mean']:.2f}% ({m['stereo-wild/new_phrases'][0]:.2f}/{m['stereo-wild/everyday_stitched'][0]:.2f}/{m['stereo-wild/penpal'][0]:.2f})",
                    flush=True,
                )
                if not improved:
                    break

    all_res = list(seen_cache.values())
    passed = [r for r in all_res if r["metrics"]["stereo-std/new_phrases"][0] <= greedy_std_new + 1e-9]
    if not passed:
        raise RuntimeError(f"No decoder config met the gate std/new_phrases <= {greedy_std_new:.2f}%!")

    # Sort by mean unseen CER, tie-breaking by smaller |beta|, then stereo-wild/new_phrases CER
    passed.sort(
        key=lambda r: (
            round(r["mean_unseen"], 4),
            abs(r["cfg"]["beta"]),
            r["metrics"]["stereo-wild/new_phrases"][0],
        )
    )
    winner = passed[0]
    win_cfg = {k: winner["cfg"][k] for k in PARAM_KEYS}
    print(f"\nEvaluated {len(all_res)} unique configs ({len(passed)} passed gate) in {time.time() - t_sweep:.1f}s")
    print("Winning stereo decoder profile:")
    print(json.dumps(win_cfg, indent=2))

    # Full 8-slice verification in main process (includes seen_phrases + CER/WER)
    tuned_beam = eval_full(lps, lx, win_cfg)
    print(format_report("AFTER (Scrubbed Lexicon + Stereo-Tuned Entropy-Gated Decoder)", greedy, tuned_beam), flush=True)

    assert tuned_beam["stereo-std/new_phrases"][0] <= greedy["stereo-std/new_phrases"][0], (
        f"Gate violated: {tuned_beam['stereo-std/new_phrases'][0]} > {greedy['stereo-std/new_phrases'][0]}"
    )

    if not args.dry_run:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["decoder"] = win_cfg
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote winning 'decoder' profile into {meta_path}")


if __name__ == "__main__":
    main()
