#!/usr/bin/env python3
"""
PenTop v3 — 11-Feature End-to-End Shaft-Aware Trainer (Warm-Started from v2!).

Expands our converged 3.59M-param v2 checkpoint (`stem[0]: 8 -> 11 channels`)
so it inherits all 26 epochs of handwriting knowledge while learning to fuse
raw camera shaft tilt (ux, uy, Δθ) directly into the Conv1D in only ~10 epochs!

Explicitly evaluates the previously-catastrophic `L=0.40x` uncalibrated lever
cliff every epoch to prove v3 eliminates it in a SINGLE forward pass!
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from model import PenTopCTCNet, NUM_CLASSES, encode_text, greedy_ctc_decode, count_parameters, normalize_target_text
from pentop_physics_v3 import sample_to_v3_features
from beam_search import WordLexicon, ctc_prefix_beam_search, compute_cer_wer
from train_v2 import (
    DATA_CACHE,
    PENPAL_CACHE,
    ENGLISH_SENTENCES_TXT,
    LEXICON_PATH,
    CKPT_DIR,
    stitch_word_drawings,
    stitch_english_sentence_from_writer_chars,
    build_heldout_everyday_english_eval,
)

IN_FEATURES_V3 = 11


class PenTopV3TrainDataset(Dataset):
    def __init__(self, cache, penpal_train, english_sentences, epoch_size=28000, seed=303):
        self.brush_phrases = list(cache["train_phrases"]) + list(cache.get("iam_train", []))
        self.penpal_phrases = list(penpal_train)
        self.english_sentences = list(english_sentences)
        self.words_by_writer = cache["train_words_by_writer"]
        self.chars_by_writer = cache["train_chars_by_writer"]
        self.common_words = cache["common_words"]
        self.word_writers = [w for w, lst in self.words_by_writer.items() if len(lst) >= 20]
        self.char_writers = [w for w, bank in self.chars_by_writer.items() if len(bank) >= 24]
        self.epoch_size = epoch_size
        self.base_seed = seed
        self.epoch = 0

    def set_epoch(self, ep: int):
        self.epoch = ep

    def __len__(self):
        return self.epoch_size

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.base_seed + self.epoch * 300007 + idx)
        r = rng.random()
        draw = None
        text = None

        if r < 0.28:
            _, text, draw_f16 = self.brush_phrases[int(rng.integers(0, len(self.brush_phrases)))]
            draw = draw_f16.astype(np.float32)
        elif r < 0.56 and self.penpal_phrases:
            _, text, draw_f16 = self.penpal_phrases[int(rng.integers(0, len(self.penpal_phrases)))]
            draw = draw_f16.astype(np.float32)
        elif r < 0.80 and self.word_writers:
            wid = self.word_writers[int(rng.integers(0, len(self.word_writers)))]
            bank = self.words_by_writer[wid]
            picked_w, picked_d = [], []
            tot = 0
            for _ in range(int(rng.integers(2, 5))):
                w_txt, w_draw = bank[int(rng.integers(0, len(bank)))]
                if tot + len(w_txt) + 1 > 34:
                    break
                picked_w.append(w_txt)
                picked_d.append(w_draw)
                tot += len(w_txt) + 1
            if picked_w:
                draw = stitch_word_drawings(picked_d, rng)
                text = " ".join(picked_w)
        else:
            wid = self.char_writers[int(rng.integers(0, len(self.char_writers)))]
            cbank = self.chars_by_writer[wid]
            chosen = []
            if self.english_sentences and rng.random() < 0.65:
                sent = self.english_sentences[int(rng.integers(0, len(self.english_sentences)))]
                toks = [t for t in sent.split() if t]
                if toks:
                    s0 = int(rng.integers(0, len(toks)))
                    tot = 0
                    for w in toks[s0 : s0 + 5]:
                        if tot + len(w) + 1 > 30:
                            break
                        chosen.append(w)
                        tot += len(w) + 1
            if not chosen:
                tot = 0
                for _ in range(int(rng.integers(2, 5))):
                    hi = 2500 if rng.random() < 0.70 else len(self.common_words)
                    w = self.common_words[int(rng.integers(0, hi))]
                    if tot + len(w) + 1 > 30:
                        break
                    chosen.append(w)
                    tot += len(w) + 1
            draw, text = stitch_english_sentence_from_writer_chars(chosen, cbank, rng)

        if draw is None or not text:
            return None

        feats, rdown = sample_to_v3_features(draw, rng, mode="train", step_ratio=0.19, max_steps=288)
        if feats is None or len(feats) < 12:
            return None
        target_ids = encode_text(text)
        out_len = (len(feats) + 1) // 2
        if len(target_ids) == 0 or out_len <= len(target_ids) + 1:
            return None
        return (
            torch.from_numpy(feats),
            torch.from_numpy(rdown),
            torch.tensor(target_ids, dtype=torch.long),
            text,
        )


class FixedEvalV3Dataset(Dataset):
    def __init__(self, samples, mode="val_clean", seed=7001, fixed_lever_mult=None, fixed_finger_blend=None):
        self.samples = samples
        self.mode = mode
        self.seed = seed
        self.fixed_lever_mult = fixed_lever_mult
        self.fixed_finger_blend = fixed_finger_blend

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.seed + idx)
        _, text, draw_f16 = self.samples[idx]
        feats, rdown = sample_to_v3_features(
            draw_f16.astype(np.float32),
            rng,
            mode=self.mode,
            step_ratio=0.19,
            max_steps=288,
            fixed_lever_mult=self.fixed_lever_mult,
            fixed_finger_blend=self.fixed_finger_blend,
        )
        if feats is None or len(feats) < 12:
            return None
        target_ids = encode_text(text)
        out_len = (len(feats) + 1) // 2
        if len(target_ids) == 0 or out_len <= len(target_ids) + 1:
            return None
        return torch.from_numpy(feats), torch.from_numpy(rdown), torch.tensor(target_ids, dtype=torch.long), text


def collate_v3(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    max_t = max(b[0].shape[0] for b in batch)
    if max_t % 2 == 1:
        max_t += 1
    B = len(batch)
    feats = torch.zeros(B, max_t, IN_FEATURES_V3, dtype=torch.float32)
    pen_down = torch.zeros(B, max_t, dtype=torch.float32)
    feat_lens = torch.zeros(B, dtype=torch.long)
    targets, texts = [], []
    target_lens = torch.zeros(B, dtype=torch.long)
    for i, (f, pd, tgt, txt) in enumerate(batch):
        feats[i, : f.shape[0]] = f
        pen_down[i, : f.shape[0]] = pd
        feat_lens[i] = f.shape[0]
        targets.append(tgt)
        target_lens[i] = len(tgt)
        texts.append(txt)
    return feats, pen_down, feat_lens, torch.cat(targets, dim=0), target_lens, texts


def warm_start_from_v2(model: PenTopCTCNet, v2_ckpt_path: Path):
    """Load all v2 weights and expand stem[0] Conv1d cleanly from 8 -> 11 input channels."""
    ckpt = torch.load(v2_ckpt_path, map_location="cpu", weights_only=False)
    v2_sd = ckpt["model_state"]
    new_sd = model.state_dict()
    loaded = 0
    for k, v in v2_sd.items():
        if k == "stem.0.weight" and v.shape[1] == 8 and new_sd[k].shape[1] == 11:
            w = torch.zeros_like(new_sd[k])
            w[:, :8, :] = v
            torch.nn.init.normal_(w[:, 8:, :], mean=0.0, std=0.015)
            new_sd[k] = w
            loaded += 1
        elif k in new_sd and new_sd[k].shape == v.shape:
            new_sd[k] = v
            loaded += 1
    model.load_state_dict(new_sd)
    print(f"Warm-started v3 (11ch) from {v2_ckpt_path.name} ({loaded}/{len(new_sd)} tensors transferred!)", flush=True)


@torch.no_grad()
def evaluate_v3(model, loader, device, lexicon=None, run_beam=False):
    model.eval()
    refs, g_hyps, b_hyps = [], [], []
    tp = fp = fn = 0
    for batch in loader:
        if batch is None:
            continue
        feats, pen_down, feat_lens, _, _, texts = batch
        lp, pp = model(feats.to(device))
        lp_np = lp.cpu().numpy()
        pp_np = pp.cpu().numpy()
        pt_np = pen_down[:, ::2].numpy()
        for i, txt in enumerate(texts):
            ot = int((feat_lens[i].item() + 1) // 2)
            refs.append(txt)
            g_hyps.append(greedy_ctc_decode(lp_np[i, :ot]))
            if run_beam and lexicon is not None:
                b_hyps.append(ctc_prefix_beam_search(lp_np[i, :ot], lexicon=lexicon, lm_weight=1.15, bigram_weight=0.65))
            pr = pp_np[i, :ot] >= 0.5
            tr = pt_np[i, :ot] >= 0.5
            tp += int(np.sum(pr & tr))
            fp += int(np.sum(pr & (~tr)))
            fn += int(np.sum((~pr) & tr))
    gc_, gw_ = compute_cer_wer(refs, g_hyps)
    bc_, bw_ = compute_cer_wer(refs, b_hyps) if b_hyps else (None, None)
    pf1 = (2.0 * tp) / max(1, 2 * tp + fp + fn) * 100.0
    return {"greedy_cer": gc_, "greedy_wer": gw_, "beam_cer": bc_, "beam_wer": bw_, "pen_f1": pf1, "samples": list(zip(refs[:6], g_hyps[:6], b_hyps[:6] if b_hyps else [""] * 6))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--epoch-size", type=int, default=26000)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=9.0e-4)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = torch.load(DATA_CACHE, weights_only=False)
    pp = torch.load(PENPAL_CACHE, weights_only=False) if PENPAL_CACHE.exists() else {"train": [], "val": []}
    eng_sents = [
        normalize_target_text(ln)
        for ln in ENGLISH_SENTENCES_TXT.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(normalize_target_text(ln)) >= 6
    ] if ENGLISH_SENTENCES_TXT.exists() else []

    train_ds = PenTopV3TrainDataset(cache, pp["train"], eng_sents, epoch_size=args.epoch_size)
    val_all = cache["val_phrases"]
    tr_set = {t for _, t, _ in cache["train_phrases"]}
    val_unseen = [x for x in val_all if x[1] not in tr_set]
    val_eng = build_heldout_everyday_english_eval(cache, count=240)
    val_pp = pp["val"][:240]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_v3, drop_last=True)
    # Four held-out benchmarks INCLUDING the brutal L=0.40x lever-cliff test!
    l_unseen = DataLoader(FixedEvalV3Dataset(val_unseen, "val_clean", 7001, fixed_lever_mult=1.0), batch_size=48, shuffle=False, collate_fn=collate_v3)
    l_eng = DataLoader(FixedEvalV3Dataset(val_eng, "val_clean", 7101, fixed_lever_mult=1.0), batch_size=48, shuffle=False, collate_fn=collate_v3)
    l_pp = DataLoader(FixedEvalV3Dataset(val_pp, "val_clean", 7201, fixed_lever_mult=1.0), batch_size=48, shuffle=False, collate_fn=collate_v3)
    l_cliff = DataLoader(FixedEvalV3Dataset(val_all[:200], "val_low_lever", 7301, fixed_lever_mult=0.40, fixed_finger_blend=0.70), batch_size=48, shuffle=False, collate_fn=collate_v3)

    model = PenTopCTCNet(in_features=IN_FEATURES_V3, num_classes=NUM_CLASSES, hidden=288, num_blocks=12).to(device)
    v2_ckpt = CKPT_DIR / "pentop_ctc_v2_best.pt"
    if v2_ckpt.exists():
        warm_start_from_v2(model, v2_ckpt)

    print(
        f"Training PenTopCTCNet v3 (11-ch shaft-aware) on {device} | params={count_parameters(model):,} | "
        f"epochs={args.epochs} x {args.epoch_size} | batch={args.batch_size}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(1, len(train_loader) * args.epochs), pct_start=0.15, anneal_strategy="cos"
    )
    lexicon = WordLexicon(LEXICON_PATH) if LEXICON_PATH.exists() else None

    best_score = 999.0
    history = []
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        train_ds.set_epoch(ep)
        model.train()
        r_loss = 0.0
        steps = 0

        for batch in train_loader:
            if batch is None:
                continue
            feats, pen_down, feat_lens, targets_cat, target_lens, _ = batch
            out_lens = (feat_lens + 1) // 2
            opt.zero_grad(set_to_none=True)
            lp, pp_out = model(feats.to(device))
            ctc_loss = F.ctc_loss(lp.transpose(0, 1).to("cpu"), targets_cat, out_lens, target_lens, blank=0, zero_infinity=True)
            pen_t = pen_down[:, ::2].to(device)
            T_out = pp_out.shape[1]
            mask = (torch.arange(T_out, device=device).unsqueeze(0) < out_lens.to(device).unsqueeze(1)).float()
            pen_loss = (F.binary_cross_entropy(pp_out.clamp(1e-5, 1.0 - 1e-5), pen_t, reduction="none") * mask).sum() / mask.sum().clamp(min=1.0)
            loss = ctc_loss.to(device) + 0.30 * pen_loss
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            sched.step()
            r_loss += float(loss.item())
            steps += 1
            if device.type == "mps" and steps % 40 == 0:
                torch.mps.empty_cache()

        e_un = evaluate_v3(model, l_unseen, device)
        e_en = evaluate_v3(model, l_eng, device)
        e_pp = evaluate_v3(model, l_pp, device)
        e_cl = evaluate_v3(model, l_cliff, device)
        ep_sec = time.time() - ep_t0

        score = 0.30 * e_un["greedy_cer"] + 0.25 * e_en["greedy_cer"] + 0.20 * e_pp["greedy_cer"] + 0.25 * e_cl["greedy_cer"]
        history.append({
            "epoch": ep,
            "loss": round(r_loss / max(1, steps), 4),
            "unseen_cer": round(e_un["greedy_cer"], 2),
            "everyday_cer": round(e_en["greedy_cer"], 2),
            "penpal_cer": round(e_pp["greedy_cer"], 2),
            "lever_cliff_04x_cer": round(e_cl["greedy_cer"], 2),
            "pen_f1": round(e_cl["pen_f1"], 2),
            "sec": round(ep_sec, 1),
        })
        print(
            f"Epoch {ep:02d}/{args.epochs} ({ep_sec:5.1f}s) | loss={r_loss/max(1,steps):.3f} | "
            f"Unseen={e_un['greedy_cer']:.2f}% | Everyday={e_en['greedy_cer']:.2f}% | "
            f"PenPal={e_pp['greedy_cer']:.2f}% | LeverCliff(0.4x)={e_cl['greedy_cer']:.2f}% | PenF1={e_cl['pen_f1']:.1f}%",
            flush=True,
        )

        if score < best_score:
            best_score = score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "in_features": IN_FEATURES_V3,
                    "hidden": 288,
                    "num_blocks": 12,
                    "epoch": ep,
                    "val_clean_cer": e_un["greedy_cer"],
                    "val_everyday_cer": e_en["greedy_cer"],
                    "val_noisy_cer": e_cl["greedy_cer"],
                    "pen_f1": e_cl["pen_f1"],
                    "version": "v3-11ch",
                },
                CKPT_DIR / "pentop_ctc_v3_best.pt",
            )

        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # Final beam-search evaluation on best v3 checkpoint (including RAW L=0.0x pen-top!)
    b_ckpt = torch.load(CKPT_DIR / "pentop_ctc_v3_best.pt", weights_only=False)
    model.load_state_dict(b_ckpt["model_state"])
    l_raw0 = DataLoader(FixedEvalV3Dataset(val_all[:200], "val_low_lever", 7401, fixed_lever_mult=0.0, fixed_finger_blend=0.70), batch_size=48, shuffle=False, collate_fn=collate_v3)

    f_un = evaluate_v3(model, l_unseen, device, lexicon=lexicon, run_beam=True)
    f_en = evaluate_v3(model, l_eng, device, lexicon=lexicon, run_beam=True)
    f_pp = evaluate_v3(model, l_pp, device, lexicon=lexicon, run_beam=True)
    f_cl = evaluate_v3(model, l_cliff, device, lexicon=lexicon, run_beam=True)
    f_r0 = evaluate_v3(model, l_raw0, device, lexicon=lexicon, run_beam=True)

    summary = {
        "version": "v3-11ch",
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "best_epoch": b_ckpt["epoch"],
        "params": count_parameters(model),
        "in_features": IN_FEATURES_V3,
        "held_out_unseen": {k: round(v, 2) for k, v in f_un.items() if k != "samples" and v is not None},
        "held_out_everyday": {**{k: round(v, 2) for k, v in f_en.items() if k != "samples" and v is not None}, "samples": f_en["samples"]},
        "held_out_penpal": {k: round(v, 2) for k, v in f_pp.items() if k != "samples" and v is not None},
        "lever_cliff_04x": {k: round(v, 2) for k, v in f_cl.items() if k != "samples" and v is not None},
        "raw_pentop_00x": {k: round(v, 2) for k, v in f_r0.items() if k != "samples" and v is not None},
        "history": history,
    }
    (CKPT_DIR / "training_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== V3 11-CH TRAINING COMPLETE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
