#!/usr/bin/env python3
"""
Low-RAM Apple Silicon MPS Trainer for PenTop Continuous-Ink CTC Recognizer.

Trains `PenTopCTCNet` (~1.28M params) on 150 real human BRUSH writers through
our 3D PenTop-ifier physics simulator (continuous ink with realistic 1-4 mm
smooth in-air lifts, camera angle foreshortening, roll, slant, jitter, and
dropouts), evaluated strictly on 20 completely held-out writers (150..169).

Designed to stay well under 1.5 GB RAM and keep the MacBook cool.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import PenTopCTCNet, IN_FEATURES, NUM_CLASSES, encode_text, greedy_ctc_decode, count_parameters
from pentop_physics import (
    strokes_to_continuous_trajectory,
    simulate_pentop_distortions,
    extract_continuous_features,
)
from beam_search import WordLexicon, ctc_prefix_beam_search, compute_cer_wer

ROOT = Path(__file__).resolve().parent
DATA_CACHE = ROOT / "data" / "brush_prepared.pt"
LEXICON_PATH = ROOT.parent / "models" / "lexicon-50k.json"
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


class BrushPenTopDataset(Dataset):
    def __init__(self, samples, mode: str = "train", seed: int = 42, stitch_prob: float = 0.25):
        self.samples = samples
        self.mode = mode
        self.stitch_prob = stitch_prob if mode == "train" else 0.0
        self.base_seed = seed
        self.epoch = 0

        # Group indices by writer for realistic same-writer multi-phrase stitching!
        self.by_writer: dict[int, list[int]] = {}
        for idx, (wid, _, _) in enumerate(samples):
            self.by_writer.setdefault(wid, []).append(idx)

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self):
        return len(self.samples)

    def _concat_two(self, draw_a: np.ndarray, draw_b: np.ndarray, rng: np.random.Generator):
        """Place two phrases from the same writer side-by-side with a natural space gap."""
        a = draw_a.astype(np.float32).copy()
        b = draw_b.astype(np.float32).copy()
        a[-1, 2] = 1.0
        b[-1, 2] = 1.0
        h_a = max(12.0, float(np.percentile(a[:, 1], 90) - np.percentile(a[:, 1], 10)))
        gap_x = h_a * rng.uniform(0.65, 1.35)
        shift_x = float(a[:, 0].max()) + gap_x - float(b[:, 0].min())
        shift_y = float(np.median(a[:, 1]) - np.median(b[:, 1])) + rng.uniform(-0.08, 0.08) * h_a
        b[:, 0] += shift_x
        b[:, 1] += shift_y
        return np.concatenate([a, b], axis=0)

    def __getitem__(self, idx: int):
        # Deterministic per-sample RNG for val, epoch-varied for train
        if self.mode == "train":
            rng = np.random.default_rng(self.base_seed + self.epoch * 100003 + idx)
        else:
            rng = np.random.default_rng(self.base_seed + idx)

        wid, text, draw_f16 = self.samples[idx]
        draw = draw_f16.astype(np.float32)

        # Optionally stitch a second short phrase from the same writer (multi-word sentences!)
        if self.stitch_prob > 0 and len(text) <= 18 and rng.random() < self.stitch_prob:
            peers = self.by_writer.get(wid, [])
            if len(peers) > 1:
                idx2 = int(peers[int(rng.integers(0, len(peers)))])
                _, text2, draw2_f16 = self.samples[idx2]
                if len(text) + 1 + len(text2) <= 38:
                    draw = self._concat_two(draw, draw2_f16, rng)
                    text = f"{text} {text2}"

        cont = strokes_to_continuous_trajectory(draw, rng, augment=(self.mode == "train"))
        if cont is None:
            return None
        xy, t_sec, pen_down, H = cont
        xy, t_sec, pen_down = simulate_pentop_distortions(xy, t_sec, pen_down, H, rng, mode=self.mode)
        feats, rdown = extract_continuous_features(xy, t_sec, pen_down, step_ratio=0.19, max_steps=288)
        if feats is None or len(feats) < 12:
            return None

        target_ids = encode_text(text)
        # Ensure CTC output length T' = (T+1)//2 is safely >= target length
        out_len = (len(feats) + 1) // 2
        if len(target_ids) == 0 or out_len <= len(target_ids) + 1:
            return None

        return (
            torch.from_numpy(feats),         # (T, 8)
            torch.from_numpy(rdown),         # (T,)
            torch.tensor(target_ids, dtype=torch.long),
            text,
        )


def collate_batch(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    max_t = max(b[0].shape[0] for b in batch)
    # Pad to even length for clean stride-2 alignment
    if max_t % 2 == 1:
        max_t += 1

    B = len(batch)
    feats = torch.zeros(B, max_t, IN_FEATURES, dtype=torch.float32)
    pen_down = torch.zeros(B, max_t, dtype=torch.float32)
    feat_lens = torch.zeros(B, dtype=torch.long)
    targets = []
    target_lens = torch.zeros(B, dtype=torch.long)
    texts = []

    for i, (f, pd, tgt, txt) in enumerate(batch):
        t = f.shape[0]
        feats[i, :t] = f
        pen_down[i, :t] = pd
        feat_lens[i] = t
        targets.append(tgt)
        target_lens[i] = len(tgt)
        texts.append(txt)

    targets_cat = torch.cat(targets, dim=0)
    return feats, pen_down, feat_lens, targets_cat, target_lens, texts


@torch.no_grad()
def evaluate(model, loader, device, lexicon=None, run_beam: bool = False, max_batches: int = 0):
    model.eval()
    refs = []
    greedy_hyps = []
    beam_hyps = []
    tp = fp = fn = 0

    for bi, batch in enumerate(loader):
        if batch is None:
            continue
        if max_batches > 0 and bi >= max_batches:
            break
        feats, pen_down, feat_lens, _, _, texts = batch
        feats_dev = feats.to(device)
        log_probs, pen_prob = model(feats_dev)
        log_probs_np = log_probs.cpu().numpy()
        pen_prob_np = pen_prob.cpu().numpy()
        pen_true_np = pen_down[:, ::2].numpy()

        for i, txt in enumerate(texts):
            out_t = int((feat_lens[i].item() + 1) // 2)
            lp = log_probs_np[i, :out_t]
            refs.append(txt)
            greedy_hyps.append(greedy_ctc_decode(lp))
            if run_beam and lexicon is not None:
                beam_hyps.append(ctc_prefix_beam_search(lp, lexicon=lexicon, beam_width=14, lm_weight=0.50))

            p_pred = pen_prob_np[i, :out_t] >= 0.5
            p_true = pen_true_np[i, :out_t] >= 0.5
            tp += int(np.sum(p_pred & p_true))
            fp += int(np.sum(p_pred & (~p_true)))
            fn += int(np.sum((~p_pred) & p_true))

    g_cer, g_wer = compute_cer_wer(refs, greedy_hyps)
    b_cer, b_wer = compute_cer_wer(refs, beam_hyps) if beam_hyps else (None, None)
    pen_f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn) * 100.0
    return {
        "greedy_cer": g_cer,
        "greedy_wer": g_wer,
        "beam_cer": b_cer,
        "beam_wer": b_wer,
        "pen_f1": pen_f1,
        "samples": list(zip(refs[:6], greedy_hyps[:6], beam_hyps[:6] if beam_hyps else [""] * 6)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.8e-3)
    parser.add_argument("--hidden", type=int, default=224)
    parser.add_argument("--max-train", type=int, default=0, help="Optional cap for smoke test")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training PenTopCTCNet on device={device} | epochs={args.epochs} | batch={args.batch_size}")

    cache = torch.load(DATA_CACHE, weights_only=False)
    train_raw = cache["train"]
    val_raw = cache["val"]
    if args.max_train > 0:
        train_raw = train_raw[: args.max_train]
        val_raw = val_raw[: max(200, args.max_train // 5)]

    train_ds = BrushPenTopDataset(train_raw, mode="train", seed=42, stitch_prob=0.25)
    val_clean_ds = BrushPenTopDataset(val_raw, mode="val_clean", seed=1001)
    val_noisy_ds = BrushPenTopDataset(val_raw, mode="val_noisy", seed=2002)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_batch,
        drop_last=True,
    )
    val_clean_loader = DataLoader(val_clean_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_batch)
    val_noisy_loader = DataLoader(val_noisy_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_batch)

    model = PenTopCTCNet(in_features=IN_FEATURES, num_classes=NUM_CLASSES, hidden=args.hidden).to(device)
    print(f"Model parameters: {count_parameters(model):,} | train={len(train_ds)} | held-out val={len(val_clean_ds)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.10,
        anneal_strategy="cos",
    )

    lexicon = WordLexicon(LEXICON_PATH) if LEXICON_PATH.exists() else None

    best_cer = 999.0
    history = []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()

        running_loss = 0.0
        running_ctc = 0.0
        running_pen = 0.0
        steps = 0

        for batch in train_loader:
            if batch is None:
                continue
            feats, pen_down, feat_lens, targets_cat, target_lens, _ = batch
            feats_dev = feats.to(device)
            out_lens = (feat_lens + 1) // 2

            optimizer.zero_grad(set_to_none=True)
            log_probs, pen_prob = model(feats_dev)

            # Compute CTCLoss on CPU (PyTorch MPS lacks native CTCLoss backward kernel,
            # while 99% of compute — Conv1D + 2-layer BiGRU — stays on Apple Silicon MPS GPU!)
            lp_ctc = log_probs.transpose(0, 1).to("cpu")  # (T', B, C)
            ctc_loss = F.ctc_loss(lp_ctc, targets_cat, out_lens, target_lens, blank=0, zero_infinity=True)

            # Auxiliary neural pen-down loss (masked to valid timesteps)
            pen_target = pen_down[:, ::2].to(device)
            T_out = pen_prob.shape[1]
            mask = (torch.arange(T_out, device=device).unsqueeze(0) < out_lens.to(device).unsqueeze(1)).float()
            pen_bce = F.binary_cross_entropy(pen_prob.clamp(1e-5, 1.0 - 1e-5), pen_target, reduction="none")
            pen_loss = (pen_bce * mask).sum() / mask.sum().clamp(min=1.0)

            loss = ctc_loss.to(device) + 0.30 * pen_loss
            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            running_ctc += float(ctc_loss.item())
            running_pen += float(pen_loss.item())
            steps += 1

        # Evaluate on completely held-out writers (150..169)
        is_final = epoch == args.epochs
        val_clean = evaluate(model, val_clean_loader, device, lexicon=lexicon, run_beam=is_final)
        val_noisy = evaluate(model, val_noisy_loader, device, lexicon=lexicon, run_beam=is_final, max_batches=16)

        ep_sec = time.time() - ep_t0
        avg_loss = running_loss / max(1, steps)
        avg_ctc = running_ctc / max(1, steps)
        avg_pen = running_pen / max(1, steps)

        row = {
            "epoch": epoch,
            "loss": round(avg_loss, 4),
            "ctc": round(avg_ctc, 4),
            "pen": round(avg_pen, 4),
            "val_clean_cer": round(val_clean["greedy_cer"], 2),
            "val_clean_wer": round(val_clean["greedy_wer"], 2),
            "val_noisy_cer": round(val_noisy["greedy_cer"], 2),
            "pen_f1": round(val_clean["pen_f1"], 2),
            "sec": round(ep_sec, 1),
        }
        if val_clean["beam_cer"] is not None:
            row["val_beam_cer"] = round(val_clean["beam_cer"], 2)
            row["val_beam_wer"] = round(val_clean["beam_wer"], 2)
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({ep_sec:4.1f}s) | "
            f"loss={avg_loss:.3f} (ctc={avg_ctc:.3f}, pen={avg_pen:.3f}) | "
            f"Held-out CER={val_clean['greedy_cer']:.2f}% (noisy={val_noisy['greedy_cer']:.2f}%) | "
            f"PenF1={val_clean['pen_f1']:.1f}%",
            flush=True,
        )

        if val_clean["greedy_cer"] < best_cer:
            best_cer = val_clean["greedy_cer"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "hidden": args.hidden,
                    "epoch": epoch,
                    "val_clean_cer": val_clean["greedy_cer"],
                    "val_noisy_cer": val_noisy["greedy_cer"],
                    "pen_f1": val_clean["pen_f1"],
                },
                CKPT_DIR / "pentop_ctc_best.pt",
            )
            if epoch == 1 or epoch % 5 == 0 or is_final:
                for r, g, b in val_clean["samples"][:3]:
                    b_str = f" | beam={b!r}" if b else ""
                    print(f"    ref={r!r:26s} -> greedy={g!r}{b_str}", flush=True)

        # Brief MPS cache release between epochs to keep RAM footprint tiny
        if device.type == "mps":
            torch.mps.empty_cache()

    # Final beam-search evaluation on best checkpoint (all held-out writers + strictly unseen phrases)!
    best_ckpt = torch.load(CKPT_DIR / "pentop_ctc_best.pt", weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    final_clean = evaluate(model, val_clean_loader, device, lexicon=lexicon, run_beam=True)
    final_noisy = evaluate(model, val_noisy_loader, device, lexicon=lexicon, run_beam=True)

    train_texts_set = {t for _, t, _ in train_raw}
    unseen_val = [item for item in val_raw if item[1] not in train_texts_set]
    final_unseen = None
    if len(unseen_val) >= 10:
        unseen_ds = BrushPenTopDataset(unseen_val, mode="val_clean", seed=3003)
        unseen_loader = DataLoader(unseen_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_batch)
        final_unseen = evaluate(model, unseen_loader, device, lexicon=lexicon, run_beam=True)

    summary = {
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "best_epoch": best_ckpt["epoch"],
        "params": count_parameters(model),
        "held_out_clean": {
            "greedy_cer": round(final_clean["greedy_cer"], 2),
            "greedy_wer": round(final_clean["greedy_wer"], 2),
            "beam_cer": round(final_clean["beam_cer"], 2),
            "beam_wer": round(final_clean["beam_wer"], 2),
            "pen_f1": round(final_clean["pen_f1"], 2),
        },
        "held_out_noisy": {
            "greedy_cer": round(final_noisy["greedy_cer"], 2),
            "greedy_wer": round(final_noisy["greedy_wer"], 2),
            "beam_cer": round(final_noisy["beam_cer"], 2),
            "beam_wer": round(final_noisy["beam_wer"], 2),
            "pen_f1": round(final_noisy["pen_f1"], 2),
        },
        "held_out_unseen_phrases": (
            {
                "count": len(unseen_val),
                "greedy_cer": round(final_unseen["greedy_cer"], 2),
                "greedy_wer": round(final_unseen["greedy_wer"], 2),
                "beam_cer": round(final_unseen["beam_cer"], 2),
                "beam_wer": round(final_unseen["beam_wer"], 2),
                "samples": final_unseen["samples"],
            }
            if final_unseen
            else None
        ),
        "samples": final_clean["samples"],
        "history": history,
    }
    (CKPT_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRAINING COMPLETE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
