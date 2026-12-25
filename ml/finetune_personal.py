#!/usr/bin/env python3
"""
PenTop Personal Fine-Tuner (~2-3 min on Apple Silicon MPS).

Supports BOTH Monocular (`PenTop v4`, 19-ch -> `models/pentop-ctc.onnx`) and
Dual-Camera Stereo 3D (`PenTop v4-Stereo`, 12-ch -> `models/pentop-v4-stereo.onnx`).

Usage:
  python3 ml/finetune_personal.py                # auto-detects stereo vs mono samples
  python3 ml/finetune_personal.py --stereo       # fine-tune 12-ch Stereo 3D model
  python3 ml/finetune_personal.py --mono         # fine-tune 19-ch Mono model

Mixes 70% of your lightly augmented real recordings (`ml/data/personal/*.json`) with
30% general handwriting replay so it adapts to your exact hand grip, pen, and camera
geometry without forgetting general English! Automatically re-exports ONNX when improved.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import PenTopCTCNet, IN_FEATURES, NUM_CLASSES, encode_text, greedy_ctc_decode, normalize_target_text
from model_v4 import PenTopV4
from features_v4 import extract_v4
from features_stereo import F_STEREO, MAX_STEPS_STEREO, STEP_RATIO_STEREO, extract_stereo_12ch
from pentop_physics import extract_continuous_features
from pentop_physics_v2 import apply_spec_augment, sample_to_v2_features
from pentop_physics_v3 import extract_11ch_features, sample_to_v3_features
import plug_v4
import sim_stereo
from beam_search import WordLexicon, ctc_prefix_beam_search, compute_cer_wer

ROOT = Path(__file__).resolve().parent
PERSONAL_DIR = ROOT / "data" / "personal"
CKPT_DIR = ROOT / "checkpoints"
V2_DATA = ROOT / "data" / "v2_dataset.pt"
LEXICON_PATH = ROOT.parent / "models" / "lexicon-50k.json"


def _raw_to_lever0_page(raw_pts, mirror_x=True, invert_y=False, y_gain=1.41, aspect=0.5625):
    valid = [p for p in raw_pts if not p.get("gap") and np.isfinite(p.get("tx", np.nan)) and np.isfinite(p.get("ty", np.nan))]
    if len(valid) < 10:
        return None
    tx = np.asarray([float(p["tx"]) for p in valid], dtype=np.float64)
    ty = np.asarray([float(p["ty"]) for p in valid], dtype=np.float64)
    ux = np.asarray([float(p.get("ux", 0.0)) for p in valid], dtype=np.float64)
    uy = np.asarray([float(p.get("uy", 1.0)) for p in valid], dtype=np.float64)
    t0 = float(valid[0].get("t", 0.0))
    t_sec = np.asarray([(float(p.get("t", t0)) - t0) / 1000.0 for p in valid], dtype=np.float32)
    x = (1.0 - tx) if mirror_x else tx
    ux = (-ux) if mirror_x else ux
    y = (aspect - ty) if invert_y else ty
    uy = (-uy) if invert_y else uy
    y = aspect * 0.5 + (y - aspect * 0.5) * y_gain
    xy = np.stack([x, y], axis=1).astype(np.float32)
    sh = np.stack([ux, uy], axis=1).astype(np.float32)
    pd = np.ones(len(valid), dtype=np.float32)
    return xy, t_sec, sh, pd


def load_personal_stereo_lines():
    """Load all recorded dual-camera Stereo 3D metric lines (xy_mm, z_mm, z_valid, t_sec, z_thresh, norm_text, fname)."""
    if not PERSONAL_DIR.exists():
        return []
    out = []
    for f in sorted(PERSONAL_DIR.glob("*.json")):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
            if obj.get("source") != "stereo-3d":
                continue
            text_lines = [ln.strip() for ln in str(obj.get("text", "")).splitlines() if ln.strip()]
            rec_lines = obj.get("lines") or []
            if not text_lines or not rec_lines:
                continue
            z_thresh = float((obj.get("stereoCalib") or {}).get("zThreshMm", 1.0))
            if len(text_lines) == len(rec_lines):
                pairs = list(zip(text_lines, rec_lines))
            else:
                pairs = [(" ".join(text_lines), [p for ln in rec_lines for p in ln])]
            for raw_txt, pts in pairs:
                norm = normalize_target_text(raw_txt)
                if len(norm) < 2:
                    continue
                valid = [
                    p for p in pts
                    if not p.get("gap")
                    and np.isfinite(p.get("xMm", np.nan))
                    and np.isfinite(p.get("yMm", np.nan))
                ]
                if len(valid) < 10:
                    continue
                xy = np.asarray([[float(p["xMm"]), float(p["yMm"])] for p in valid], dtype=np.float64)
                z = np.asarray([float(p.get("zMm", 0.0)) for p in valid], dtype=np.float64)
                zv = np.asarray([1.0 if p.get("zValid", True) else 0.0 for p in valid], dtype=np.float64)
                t0 = float(valid[0].get("t", 0.0))
                t_sec = np.asarray([(float(p.get("t", t0)) - t0) / 1000.0 for p in valid], dtype=np.float64)
                out.append((xy, z, zv, t_sec, z_thresh, norm, f.name))
        except Exception:
            continue
    return out


class StereoPersonalFineTuneDataset(Dataset):
    def __init__(self, personal_items, replay_phrases, samples_per_epoch: int = 800, seed: int = 99):
        self.personal = personal_items
        self.replay = replay_phrases
        self.n = samples_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + self.epoch * 10007 + idx)
        if rng.random() < 0.70 or not self.replay:
            xy, z, zv, t_sec, z_thresh, text, _ = self.personal[int(rng.integers(0, len(self.personal)))]
            xy = xy.copy()
            z = z.copy()
            zv = zv.copy()
            cx, cy = float(xy[:, 0].mean()), float(np.median(xy[:, 1]))
            xy[:, 0] -= cx
            xy[:, 1] -= cy
            shear = float(rng.uniform(-0.08, 0.08))
            sx = float(rng.uniform(0.92, 1.08))
            sy = float(rng.uniform(0.92, 1.08))
            xy[:, 0] = xy[:, 0] * sx + xy[:, 1] * shear
            xy[:, 1] = xy[:, 1] * sy
            xy += rng.normal(0.0, float(rng.uniform(0.0, 0.22)), size=xy.shape)
            z = z * float(rng.uniform(0.90, 1.12)) + rng.normal(0.0, float(rng.uniform(0.0, 0.14)), size=z.shape)
            z = np.where(zv > 0.5, z, 0.0)
            zt = float(np.clip(z_thresh + rng.uniform(-0.20, 0.20), 0.65, 2.2))
            feats = extract_stereo_12ch(xy, z, t_sec, z_valid=zv, z_thresh_mm=zt, max_steps=MAX_STEPS_STEREO)
            if feats is None:
                return None
            feats = apply_spec_augment(feats, rng)
        else:
            _, text, draw_f16 = self.replay[int(rng.integers(0, len(self.replay)))]
            res = sim_stereo.train_sample(draw_f16.astype(np.float32), rng)
            feats = res[0] if res is not None else None
            if feats is None:
                return None

        target_ids = encode_text(text)
        out_len = (len(feats) + 1) // 2
        if len(target_ids) == 0 or out_len <= len(target_ids) + 1:
            return None
        return torch.from_numpy(feats), torch.tensor(target_ids, dtype=torch.long), text


def load_personal_lines(prefer_raw_lever0: bool = False):
    """Load all recorded (xy, t_sec, shaft_u, pd, norm_text, fname, y_gain, flat) line samples."""
    if not PERSONAL_DIR.exists():
        return []
    out = []
    for f in sorted(PERSONAL_DIR.glob("*.json")):
        try:
            obj = json.loads(f.read_text(encoding="utf-8"))
            text_lines = [ln.strip() for ln in str(obj.get("text", "")).splitlines() if ln.strip()]
            raw_lines = obj.get("rawLines") or []
            rec_lines = obj.get("lines") or []
            use_raw = prefer_raw_lever0 and len(raw_lines) > 0
            src_lines = raw_lines if use_raw else rec_lines
            if not text_lines or not src_lines:
                continue
            y_gain = float(obj.get("yGain", 1.41))
            flat = bool(obj.get("invertY", False))
            mirror_x = bool(obj.get("mirrorX", True))
            # Match 1:1 if line counts agree, else join all text onto first/concatenated line
            if len(text_lines) == len(src_lines):
                pairs = list(zip(text_lines, src_lines))
            else:
                pairs = [(" ".join(text_lines), [p for ln in src_lines for p in ln])]
            for raw_txt, pts in pairs:
                norm = normalize_target_text(raw_txt)
                if len(norm) < 2:
                    continue
                if use_raw:
                    conv = _raw_to_lever0_page(pts, mirror_x=mirror_x, invert_y=flat, y_gain=y_gain)
                    if conv is None:
                        continue
                    xy, t_sec, shaft_u, pd = conv
                else:
                    valid = [p for p in pts if not p.get("gap") and np.isfinite(p.get("x", np.nan)) and np.isfinite(p.get("y", np.nan))]
                    if len(valid) < 10:
                        continue
                    xy = np.asarray([[float(p["x"]), float(p["y"])] for p in valid], dtype=np.float32)
                    has_u = any("ux" in p and "uy" in p for p in valid)
                    shaft_u = (
                        np.asarray([[float(p.get("ux", 0.0)), float(p.get("uy", 1.0))] for p in valid], dtype=np.float32)
                        if has_u
                        else None
                    )
                    t0 = float(valid[0].get("t", 0.0))
                    t_sec = np.asarray([(float(p.get("t", t0)) - t0) / 1000.0 for p in valid], dtype=np.float32)
                    pd = np.asarray([1.0 if p.get("penDown", True) else 0.0 for p in valid], dtype=np.float32)
                out.append((xy, t_sec, shaft_u, pd, norm, f.name, y_gain, flat))
        except Exception:
            continue
    return out


class PersonalFineTuneDataset(Dataset):
    def __init__(self, personal_items, replay_phrases, in_features: int = 19, samples_per_epoch: int = 800, seed: int = 99):
        self.personal = personal_items
        self.replay = replay_phrases
        self.in_features = in_features
        self.n = samples_per_epoch
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + self.epoch * 10007 + idx)
        # 70% user's real webcam samples (lightly augmented), 30% general handwriting replay
        if rng.random() < 0.70 or not self.replay:
            xy, t_sec, shaft_u, pen_down, text, _, y_gain, flat = self.personal[int(rng.integers(0, len(self.personal)))]
            xy = xy.copy()
            q10, q90 = np.percentile(xy[:, 1], [10, 90])
            H = max(1e-4, float(q90 - q10))
            cx, cy = float(xy[:, 0].mean()), float(np.median(xy[:, 1]))
            xy[:, 0] -= cx
            xy[:, 1] -= cy
            shear = float(rng.uniform(-0.10, 0.10))
            sx = float(rng.uniform(0.90, 1.10))
            sy = float(rng.uniform(0.90, 1.10))
            xy[:, 0] = xy[:, 0] * sx + xy[:, 1] * shear
            xy[:, 1] = xy[:, 1] * sy
            if shaft_u is not None:  # the drawn shaft goes through the same stretch and shear
                shaft_u = np.stack([shaft_u[:, 0] * sx + shaft_u[:, 1] * shear, shaft_u[:, 1] * sy], axis=1)
                shaft_u = (shaft_u / np.maximum(1e-6, np.linalg.norm(shaft_u, axis=1, keepdims=True))).astype(np.float32)
            xy += rng.normal(0.0, H * float(rng.uniform(0.0, 0.02)), size=xy.shape).astype(np.float32)
            if self.in_features >= 19:
                feats = extract_v4(xy, t_sec, shaft_u, y_gain=y_gain, max_steps=448, flat=flat)
            elif self.in_features >= 11:
                feats, _ = extract_11ch_features(xy, t_sec, shaft_u, pen_down, step_ratio=0.19, max_steps=288)
            else:
                feats, _ = extract_continuous_features(xy, t_sec, pen_down, step_ratio=0.19, max_steps=288)
            if feats is None:
                return None
            feats = apply_spec_augment(feats, rng)
        else:
            _, text, draw_f16 = self.replay[int(rng.integers(0, len(self.replay)))]
            if self.in_features >= 19:
                res = plug_v4.train_sample(draw_f16.astype(np.float32), rng)
                feats = res[0] if res is not None else None
            elif self.in_features >= 11:
                feats, _ = sample_to_v3_features(draw_f16.astype(np.float32), rng, mode="train", step_ratio=0.19, max_steps=288)
            else:
                feats, _ = sample_to_v2_features(draw_f16.astype(np.float32), rng, mode="train", step_ratio=0.19, max_steps=288)
            if feats is None:
                return None

        target_ids = encode_text(text)
        out_len = (len(feats) + 1) // 2
        if len(target_ids) == 0 or out_len <= len(target_ids) + 1:
            return None
        return torch.from_numpy(feats), torch.tensor(target_ids, dtype=torch.long), text


def collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    B = len(batch)
    F_dim = batch[0][0].shape[1]
    # v4 (19-ch mono & 12-ch stereo) masks lengths dynamically; v3/v2 pad to fixed 288
    max_t = max(f.shape[0] for f, _, _ in batch) if F_dim in (12, 19) else 288
    max_t += max_t % 2
    feats = torch.zeros(B, max_t, F_dim, dtype=torch.float32)
    feat_lens = torch.zeros(B, dtype=torch.long)
    targets = []
    target_lens = torch.zeros(B, dtype=torch.long)
    texts = []
    for i, (f, tgt, txt) in enumerate(batch):
        feats[i, : f.shape[0]] = f
        feat_lens[i] = f.shape[0]
        targets.append(tgt)
        target_lens[i] = len(tgt)
        texts.append(txt)
    return feats, feat_lens, torch.cat(targets, dim=0), target_lens, texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--base-ckpt", type=str, default="")
    parser.add_argument("--stereo", action="store_true", help="fine-tune the 12-ch Dual-Camera Stereo 3D model")
    parser.add_argument("--mono", action="store_true", help="force monocular 19-ch model fine-tuning")
    parser.add_argument("--force", action="store_true", help="install the model even if the held-out lines did not improve")
    args = parser.parse_args()

    stereo_items = load_personal_stereo_lines()
    use_stereo = args.stereo or (not args.mono and len(stereo_items) >= 5 and (CKPT_DIR / "pentop_v4_stereo_best.pt").exists())

    if use_stereo:
        base_path = Path(args.base_ckpt) if args.base_ckpt else (CKPT_DIR / "pentop_v4_stereo_best.pt")
        if not base_path.exists():
            print(f"Stereo base checkpoint not found at {base_path}. Train PenTop v4-Stereo first!")
            sys.exit(1)
        ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
        is_v4 = True
        in_features = int(ckpt["config"].in_features)
        hidden = int(ckpt["config"].hidden)
        num_blocks = int(ckpt["config"].blocks)
        items = stereo_items
        if len(items) < 5:
            print(f"Found only {len(items)} Stereo 3D personal samples in {PERSONAL_DIR}.")
            print("Record at least 10-50 dual-camera sentences in PenTop (3D Dual-Cam ON -> Personal Fine-Tuning Deck) first!")
            sys.exit(1)
        text_idx = 5
    else:
        base_path = Path(args.base_ckpt) if args.base_ckpt else next(
            (p for p in [
                CKPT_DIR / "pentop_ctc_v4_best.pt",
                CKPT_DIR / "pentop_ctc_v3_best.pt",
                CKPT_DIR / "pentop_ctc_v2_best.pt",
                CKPT_DIR / "pentop_ctc_best.pt",
            ] if p.exists()),
            CKPT_DIR / "pentop_ctc_v4_best.pt",
        )
        ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
        is_v4 = "config" in ckpt
        in_features = int(ckpt["config"].in_features) if is_v4 else int(ckpt.get("in_features", IN_FEATURES))
        hidden = int(ckpt["config"].hidden) if is_v4 else int(ckpt.get("hidden", 224))
        num_blocks = int(ckpt["config"].blocks) if is_v4 else int(ckpt.get("num_blocks", 10))
        items = load_personal_lines(prefer_raw_lever0=is_v4)
        if len(items) < 5:
            print(f"Found only {len(items)} personal samples in {PERSONAL_DIR}.")
            print("Record at least 10-40 real sentences in PenTop (Settings -> Decoding -> Personal Fine-Tuning Deck) first!")
            sys.exit(1)
        text_idx = 4

    # Hold out ~20% of user's own recordings for honest personal validation!
    # Split by prompt: the deck cycles, so the same sentence can be recorded twice and must not sit on both sides.
    texts = sorted({it[text_idx] for it in items})
    np.random.default_rng(0).shuffle(texts)
    held = set(texts[: max(2, len(texts) // 5)])
    val_items = [it for it in items if it[text_idx] in held]
    train_items = [it for it in items if it[text_idx] not in held]
    if len(train_items) < 3:
        print("Too few different sentences: record more prompts first.")
        sys.exit(1)

    replay = []
    if V2_DATA.exists():
        v2c = torch.load(V2_DATA, weights_only=False)
        replay = v2c.get("train_phrases", [])[:4000]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if is_v4:
        model = PenTopV4(ckpt["config"]).to(device)
    else:
        model = PenTopCTCNet(in_features=in_features, num_classes=NUM_CLASSES, hidden=hidden, num_blocks=num_blocks).to(device)
    model.load_state_dict(ckpt["model_state"])

    mode_lbl = "v4-stereo 12ch" if use_stereo else f"{'v4 ' if is_v4 else ''}{in_features}ch"
    print(
        f"Fine-tuning from {base_path.name} ({mode_lbl}) on {device} | personal train={len(train_items)}, personal val={len(val_items)} | epochs={args.epochs}",
        flush=True,
    )

    lexicon = WordLexicon(LEXICON_PATH) if LEXICON_PATH.exists() else None

    @torch.no_grad()
    def eval_personal():
        model.eval()
        refs, hyps, bhyps = [], [], []
        for it in val_items:
            if use_stereo:
                xy, z, zv, t_sec, z_thresh, text, _ = it
                feats = extract_stereo_12ch(xy, z, t_sec, z_valid=zv, z_thresh_mm=z_thresh, max_steps=MAX_STEPS_STEREO)
            else:
                xy, t_sec, shaft_u, pen_down, text, _, y_gain, flat = it
                if is_v4:
                    feats = extract_v4(xy, t_sec, shaft_u, y_gain=y_gain, max_steps=448, flat=flat)
                elif in_features >= 11:
                    feats, _ = extract_11ch_features(xy, t_sec, shaft_u, pen_down, step_ratio=0.19, max_steps=288)
                else:
                    feats, _ = extract_continuous_features(xy, t_sec, pen_down, step_ratio=0.19, max_steps=288)
            if feats is None:
                continue
            if is_v4:
                x = torch.from_numpy(feats).unsqueeze(0).to(device)
                lp = model(x, torch.tensor([len(feats)], device=device))[0]
            else:
                x = torch.zeros(1, 288, feats.shape[1])
                x[0, : len(feats)] = torch.from_numpy(feats)
                lp, _ = model(x.to(device))
            lp_np = lp[0, : (len(feats) + 1) // 2].cpu().numpy()
            refs.append(text)
            hyps.append(greedy_ctc_decode(lp_np))
            if lexicon:
                bhyps.append(ctc_prefix_beam_search(lp_np, lexicon=lexicon))
        g_cer, g_wer = compute_cer_wer(refs, hyps)
        b_cer, b_wer = compute_cer_wer(refs, bhyps) if bhyps else (g_cer, g_wer)
        return g_cer, g_wer, b_cer, b_wer, list(zip(refs, hyps, bhyps))

    pre_g, _, pre_b, _, _ = eval_personal()
    print(f"Before fine-tuning on your real clips -> Greedy CER={pre_g:.2f}% | Beam CER={pre_b:.2f}%", flush=True)

    if use_stereo:
        ds = StereoPersonalFineTuneDataset(train_items, replay, samples_per_epoch=max(320, len(train_items) * 16))
    else:
        ds = PersonalFineTuneDataset(train_items, replay, in_features=in_features, samples_per_epoch=max(320, len(train_items) * 16))
    loader = DataLoader(ds, batch_size=16 if is_v4 else 24, shuffle=True, num_workers=0, collate_fn=collate, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loader))

    best_cer = pre_g
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        ds.set_epoch(ep)
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.eval()  # keep the base statistics; a few lines cannot re-estimate them
        tot_loss = 0.0
        steps = 0
        for batch in loader:
            if batch is None:
                continue
            feats, feat_lens, targets, target_lens, _ = batch
            out_lens = (feat_lens + 1) // 2
            opt.zero_grad(set_to_none=True)
            if is_v4:
                lp = model(feats.to(device), feat_lens.to(device))[0]
            else:
                lp, _ = model(feats.to(device))
            loss = F.ctc_loss(lp.transpose(0, 1).to("cpu"), targets, out_lens, target_lens, blank=0, zero_infinity=True).to(device)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())
            steps += 1

        g_cer, g_wer, b_cer, b_wer, samps = eval_personal()
        print(f"Epoch {ep:02d}/{args.epochs} | loss={tot_loss/max(1,steps):.3f} | Personal Val CER: greedy={g_cer:.2f}%, beam={b_cer:.2f}%", flush=True)

    # The last epoch is the result: choosing the best epoch on the held-out lines would make the reported number too good.
    best_cer = g_cer
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    ckpt_prefix = "pentop_v4_stereo_personal" if use_stereo else "pentop_ctc_personal"
    out_ckpt = CKPT_DIR / f"{ckpt_prefix}_best.pt"
    if best_cer >= pre_g and not args.force:
        out_ckpt = CKPT_DIR / f"{ckpt_prefix}_rejected.pt"
    save_obj = {
        "model_state": best_state,
        "in_features": in_features,
        "hidden": hidden,
        "num_blocks": num_blocks,
        "epoch": args.epochs,
        "val_clean_cer": best_cer,
        "val_noisy_cer": ckpt.get("val_noisy_cer", 0),
        "pen_f1": ckpt.get("pen_f1", 0),
        "version": f"{'v4-stereo' if use_stereo else ('v4' if is_v4 else ckpt.get('version', 'v3'))}-personal",
    }
    if is_v4:
        save_obj["config"] = ckpt["config"]
    torch.save(save_obj, out_ckpt)
    print(f"\nPersonal fine-tuning complete in {(time.time()-t0)/60:.1f} min! Saved {out_ckpt.name} (Personal CER {pre_g:.1f}% -> {best_cer:.1f}%)")
    if out_ckpt.name.endswith("rejected.pt"):
        print(f"Held-out lines did not improve ({pre_g:.1f}% -> {best_cer:.1f}%), so the browser model was left alone. Use --force to install it anyway.")
        return
    live_name = "pentop-v4-stereo.onnx" if use_stereo else "pentop-ctc.onnx"
    live = ROOT.parent / "models" / live_name
    backup = live.with_name(f"{live.stem}.base.onnx")
    if live.exists() and not backup.exists():
        shutil.copy2(live, backup)
        print(f"Kept the previous model as {backup.name}")
    print(f"Exporting updated models/{live_name} ...")
    if use_stereo:
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "export_v4.py"),
                "--ckpt", str(out_ckpt),
                "--out", str(live),
                "--steps", str(MAX_STEPS_STEREO),
                "--step-ratio", str(STEP_RATIO_STEREO),
                "--version", "v4-stereo",
            ],
            check=True,
        )
    elif is_v4:
        subprocess.run([sys.executable, str(ROOT / "export_v4.py"), "--ckpt", str(out_ckpt), "--out", str(live), "--steps", "448"], check=True)
    else:
        subprocess.run([sys.executable, str(ROOT / "export_onnx.py"), "--ckpt", str(out_ckpt)], check=True)
    print("Done! Hard-refresh http://localhost:4173 to use your personalized PenTop neural model.")


if __name__ == "__main__":
    main()
