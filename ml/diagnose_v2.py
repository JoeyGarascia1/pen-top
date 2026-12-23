#!/usr/bin/env python3
"""
Diagnostics for the 8-feature PenTop v2 model. Expects a v2 export at
`models/pentop-ctc.onnx`, so it does not run against the included 11-feature v3 model.

  1. Error Anatomy & Top Character Confusion Matrix (subs / ins / dels / space errors)
  2. Physics Sensitivity Ablations (camera elevation angle, finger-pivot ratio,
     lever calibration error, lift height, FPS)
  3. Decoder Speed & Accuracy Ablations (greedy vs beam width vs blank-frame
     pruning speedup vs LM weight)
  4. FP32 vs INT8 ONNX CPU Inference Speed Breakdown (model vs feature extraction vs beam)
"""
import collections
import math
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch

from model import PenTopCTCNet, IN_FEATURES, NUM_CLASSES, VOCAB, greedy_ctc_decode
from pentop_physics import extract_continuous_features
from pentop_physics_v2 import strokes_to_3d_nib_trajectory, _smooth_1d, sample_to_v2_features
from beam_search import WordLexicon, ctc_prefix_beam_search, compute_cer_wer
from train_v2 import build_heldout_everyday_english_eval

ROOT = Path(__file__).resolve().parent
DATA_CACHE = ROOT / "data" / "v2_dataset.pt"
PENPAL_CACHE = ROOT / "data" / "penpal_prepared.pt"
CKPT_PATH = ROOT / "checkpoints" / "pentop_ctc_v2_best.pt"
ONNX_INT8 = ROOT.parent / "models" / "pentop-ctc.onnx"
LEX_PATH = ROOT.parent / "models" / "lexicon-50k.json"


def align_edits(ref: str, hyp: str):
    """Return (subs, ins, dels, confusions_counter) via Levenshtein backtrace."""
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    i, j = m, n
    subs = ins = dels = 0
    confs = collections.Counter()
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            subs += 1
            confs[(ref[i - 1], hyp[j - 1])] += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            confs[(ref[i - 1], "<DEL>")] += 1
            i -= 1
            j -= 1 if False else 0
        else:
            ins += 1
            confs[("<INS>", hyp[j - 1])] += 1
            j -= 1
    return subs, ins, dels, confs


def controlled_3d_sim(draw, rng, elev_deg=45.0, finger_blend=0.5, lever_err=1.0, angle_noise_deg=0.5, lift_mm=2.2, fps=30.0):
    """Deterministic single-factor physics sweep for ablation testing."""
    nib = strokes_to_3d_nib_trajectory(draw.astype(np.float32), rng, augment=False)
    if nib is None:
        return None
    xyz, t_sec, pen_down, letter_h_mm = nib
    # Rescale z to exact requested lift_mm
    if xyz[:, 2].max() > 1e-4:
        xyz[:, 2] *= (lift_mm / float(xyz[:, 2].max()))

    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    M = len(x)
    L_pen = 140.0
    L_grip = 36.0
    x_arm = _smooth_1d(x, 15.0)
    y_arm = _smooth_1d(y, 15.0)
    dx_f = (x - x_arm) * finger_blend
    dy_f = (y - y_arm) * finger_blend

    lean_x, lean_y = 0.15, 0.50
    lean_z = math.sqrt(1.0 - lean_x * lean_x - lean_y * lean_y)
    sx = lean_x - dx_f / L_grip
    sy = lean_y - dy_f / L_grip
    sz = np.full(M, lean_z, dtype=np.float32)
    sn = np.sqrt(sx * sx + sy * sy + sz * sz)
    ux, uy, uz = sx / sn, sy / sn, sz / sn

    top_x = x + L_pen * ux
    top_y = y + L_pen * uy
    top_z = z + L_pen * uz

    th = math.radians(elev_deg)
    sin_th, cos_th = math.sin(th), math.cos(th)
    cam_tx = top_x
    cam_ty = top_y * sin_th - top_z * cos_th
    cam_dx = -ux
    cam_dy = -uy * sin_th + uz * cos_th

    if angle_noise_deg > 0:
        ang_n = _smooth_1d(rng.normal(0.0, math.radians(angle_noise_deg), size=M).astype(np.float32), 2.5)
        cn, sn_a = np.cos(ang_n), np.sin(ang_n)
        mdx = cam_dx * cn - cam_dy * sn_a
        mdy = cam_dx * sn_a + cam_dy * cn
    else:
        mdx, mdy = cam_dx, cam_dy

    L_est = L_pen * lever_err
    rec_x = cam_tx + L_est * mdx
    rec_y = (cam_ty + L_est * mdy) / max(0.18, sin_th)

    t_end = float(t_sec[-1])
    n_f = max(8, int(t_end * fps))
    t_cam = np.linspace(0.0, t_end, n_f, dtype=np.float32)
    xc = np.interp(t_cam, t_sec, rec_x).astype(np.float32)
    yc = np.interp(t_cam, t_sec, rec_y).astype(np.float32)
    xy = np.stack([xc, yc], axis=1)
    feats, _ = extract_continuous_features(xy, t_cam, None, step_ratio=0.19, max_steps=288)
    return feats


def fast_blank_pruned_beam_search(log_probs, lexicon, beam_width=14, lm_weight=0.55, top_k=6, blank_skip_thresh=-0.02):
    """
    Optimization test: skip timesteps where P(blank) > 98% (log_prob > -0.02),
    which are ~60-75% of all CTC frames! Huge speedup with near-zero accuracy loss.
    """
    T, C = log_probs.shape
    keep_rows = [t for t in range(T) if log_probs[t, 0] < blank_skip_thresh]
    if not keep_rows:
        return ""
    # Always preserve at least 1 blank between separated non-blank clusters so repeated letters ('oo','ll') stay intact!
    compressed = []
    prev_t = -2
    for t in keep_rows:
        if compressed and t > prev_t + 1:
            compressed.append(log_probs[t - 1])  # Insert 1 blank separator frame
        compressed.append(log_probs[t])
        prev_t = t
    sub_lp = np.stack(compressed, axis=0)
    return ctc_prefix_beam_search(sub_lp, lexicon=lexicon, beam_width=beam_width, lm_weight=lm_weight, top_k_chars=top_k)


def main():
    print("Loading datasets, ONNX INT8 model, and lexicon ...")
    cache = torch.load(DATA_CACHE, weights_only=False)
    pp_cache = torch.load(PENPAL_CACHE, weights_only=False)
    lexicon = WordLexicon(LEX_PATH)
    sess = ort.InferenceSession(str(ONNX_INT8), providers=["CPUExecutionProvider"])

    val_all = cache["val_phrases"]
    train_texts = {t for _, t, _ in cache["train_phrases"]}
    val_unseen = [x for x in val_all if x[1] not in train_texts]
    val_eng = build_heldout_everyday_english_eval(cache, count=200)
    val_pp = pp_cache["val"][:200]

    # =========================================================================
    # 1. ERROR ANATOMY & TOP CONFUSIONS (on Unseen Everyday English + Unseen BRUSH)
    # =========================================================================
    print("\n=== 1. ERROR ANATOMY & CHARACTER CONFUSIONS (ONNX INT8) ===")
    rng = np.random.default_rng(42)
    for label, subset in [
        ("Unseen Everyday English (200)", val_eng),
        ("Strictly Unseen BRUSH (169)", val_unseen),
        ("Held-out PenPal Natural English (200)", val_pp),
    ]:
        refs, hyps = [], []
        tot_s = tot_i = tot_d = 0
        confs = collections.Counter()
        cached_lps = []
        for _, txt, draw in subset:
            f, _ = sample_to_v2_features(draw.astype(np.float32), rng, mode="val_clean")
            if f is None:
                continue
            lp, _ = sess.run(None, {"features": f[None, :, :]})
            hyp = greedy_ctc_decode(lp[0])
            refs.append(txt)
            hyps.append(hyp)
            cached_lps.append((txt, lp[0]))
            s, ins, d, cf = align_edits(txt, hyp)
            tot_s += s; tot_i += ins; tot_d += d
            confs.update(cf)

        cer, wer = compute_cer_wer(refs, hyps)
        tot_err = max(1, tot_s + tot_i + tot_d)
        top8 = [(f"{a}->{b}", c) for (a, b), c in confs.most_common(10)]
        print(f"\n[{label}] Greedy CER={cer:.2f}% | WER={wer:.2f}%")
        print(f"  Edit breakdown: Subs={tot_s} ({100*tot_s/tot_err:.0f}%), Dels={tot_d} ({100*tot_d/tot_err:.0f}%), Ins={tot_i} ({100*tot_i/tot_err:.0f}%)")
        print(f"  Top confusions: {top8}")

        # Quick error analysis by word length (short words <=3 vs long words >=5)
        if "Everyday" in label:
            eng_lps = cached_lps

    # =========================================================================
    # 2. PHYSICS SENSITIVITY ABLATIONS (same 120 held-out writers, varying 1 variable at a time!)
    # =========================================================================
    print("\n=== 2. PHYSICS SENSITIVITY ABLATION (120 Held-out BRUSH Writers) ===")
    phys_sub = val_all[:120]

    def run_phys(name, **kw):
        r2 = np.random.default_rng(77)
        refs, hyps = [], []
        for _, txt, draw in phys_sub:
            f = controlled_3d_sim(draw, r2, **kw)
            if f is None:
                continue
            lp, _ = sess.run(None, {"features": f[None, :, :]})
            refs.append(txt)
            hyps.append(greedy_ctc_decode(lp[0]))
        cer, wer = compute_cer_wer(refs, hyps)
        print(f"  {name:42s} -> CER={cer:5.2f}% | WER={wer:5.2f}%")

    print("-- Camera Elevation Angle (ideal = 45°-60°, flat laptop = 15°) --")
    for deg in (15, 25, 35, 45, 60):
        run_phys(f"Camera angle = {deg}° (1/sinθ={1/math.sin(math.radians(deg)):.2f}x)", elev_deg=deg)

    print("-- Arm vs. Finger Pivoting (with 0.5° angle noise) --")
    for fb in (0.0, 0.35, 0.70, 1.0):
        run_phys(f"Finger pivot blend = {int(fb*100)}%", finger_blend=fb)

    print("-- Lever-Length L Calibration Error (true=1.0x, raw top=0.0x) --")
    for le in (0.0, 0.5, 0.8, 1.0, 1.25, 1.5):
        run_phys(f"Lever estimate = {le:.2f}x true L", lever_err=le, finger_blend=0.6)

    print("-- HD Barrel-Edge Angle Noise (RANSAC precision) --")
    for an in (0.0, 0.3, 0.7, 1.2, 2.0):
        run_phys(f"Shaft angle noise = ±{an:.1f}°", angle_noise_deg=an, finger_blend=0.5)

    print("-- Pen Lift Height Above Paper --")
    for lm in (0.5, 1.5, 3.0, 6.0, 12.0):
        run_phys(f"Pen lift height = {lm:.1f} mm", lift_mm=lm)

    print("-- Camera Frame Rate (FPS) --")
    for fps in (15, 24, 30, 60):
        run_phys(f"Camera FPS = {fps} fps", fps=fps)

    # =========================================================================
    # 3. DECODER & BEAM-SEARCH SPEED + ACCURACY ABLATION
    # =========================================================================
    print("\n=== 3. DECODER & BLANK-PRUNING SPEED/ACCURACY ABLATION (Everyday English 200) ===")
    refs = [t for t, _ in eng_lps]

    # Greedy timing
    t0 = time.perf_counter()
    g_hyps = [greedy_ctc_decode(lp) for _, lp in eng_lps]
    t_g = (time.perf_counter() - t0) * 1000 / len(eng_lps)
    g_cer, g_wer = compute_cer_wer(refs, g_hyps)
    print(f"  Greedy (no LM)                             -> CER={g_cer:5.2f}% | WER={g_wer:5.2f}% | {t_g:5.2f} ms/line")

    for lmw in (0.35, 0.50, 0.75, 1.05):
        t0 = time.perf_counter()
        b_hyps = [ctc_prefix_beam_search(lp, lexicon=lexicon, beam_width=14, lm_weight=lmw) for _, lp in eng_lps]
        t_b = (time.perf_counter() - t0) * 1000 / len(eng_lps)
        b_cer, b_wer = compute_cer_wer(refs, b_hyps)
        print(f"  Full Beam (w=14, lm={lmw:.2f})                  -> CER={b_cer:5.2f}% | WER={b_wer:5.2f}% | {t_b:5.2f} ms/line")

    for thresh in (-0.02, -0.05, -0.10):
        t0 = time.perf_counter()
        fb_hyps = [fast_blank_pruned_beam_search(lp, lexicon=lexicon, beam_width=14, lm_weight=0.75, blank_skip_thresh=thresh) for _, lp in eng_lps]
        t_fb = (time.perf_counter() - t0) * 1000 / len(eng_lps)
        fb_cer, fb_wer = compute_cer_wer(refs, fb_hyps)
        kept_pct = np.mean([np.mean(lp[:, 0] < thresh) * 100 for _, lp in eng_lps])
        print(f"  Blank-Pruned Beam (th={thresh:5.2f}, kept={kept_pct:4.1f}%) -> CER={fb_cer:5.2f}% | WER={fb_wer:5.2f}% | {t_fb:5.2f} ms/line")

    # =========================================================================
    # 4. END-TO-END TIMING PROFILE (Feature Extraction vs ONNX INT8 vs Beam Search)
    # =========================================================================
    print("\n=== 4. INFERENCE LATENCY BREAKDOWN (CPU ONNX INT8, seq_len=160-288) ===")
    for seq_len in (120, 200, 288):
        x = np.random.randn(1, seq_len, IN_FEATURES).astype(np.float32)
        _ = sess.run(None, {"features": x})  # warmup
        t0 = time.perf_counter()
        for _ in range(25):
            _ = sess.run(None, {"features": x})
        ms = (time.perf_counter() - t0) * 1000 / 25
        print(f"  ONNX INT8 forward (T={seq_len:3d}) -> {ms:5.2f} ms")


if __name__ == "__main__":
    main()
