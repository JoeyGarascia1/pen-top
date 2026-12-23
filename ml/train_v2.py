#!/usr/bin/env python3
"""
PenTop v2 Beefed-Up Trainer (12 QuartzNet-SE blocks; the released run used hidden=288, 3.59M params).

Fixes v1's phrase-memorization bottleneck (1.42% seen vs 15.25% unseen CER) by:
  1. Training on a balanced 3-way mix every epoch:
       - 35% Original BRUSH full phrases (+ 100% of IAM-OnDB if present!)
       - 35% Same-writer word-remixed sentences (from 78k sliced real human words)
       - 30% Everyday English sentences assembled from real human sliced chars
             of the same writer (top 12,000 English words from en_50k.txt!)
  2. Passing every sample through True 3D Rigid-Rod PenTop Physics + SpecAugment
  3. Selecting best checkpoint by UNSEEN-PHRASE + UNSEEN-WRITER generalization!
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

from model import PenTopCTCNet, IN_FEATURES, NUM_CLASSES, encode_text, greedy_ctc_decode, count_parameters
from pentop_physics_v2 import sample_to_v2_features
from beam_search import WordLexicon, ctc_prefix_beam_search, compute_cer_wer

ROOT = Path(__file__).resolve().parent
DATA_CACHE = ROOT / "data" / "v2_dataset.pt"
PENPAL_CACHE = ROOT / "data" / "penpal_prepared.pt"
ENGLISH_SENTENCES_TXT = ROOT / "data" / "english_sentences.txt"
LEXICON_PATH = ROOT.parent / "models" / "lexicon-50k.json"
CKPT_DIR = ROOT / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def stitch_word_drawings(word_draws: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Stitch a list of real human word stroke arrays side-by-side with natural spacing."""
    parts = []
    cursor_x = 0.0
    for idx, wd in enumerate(word_draws):
        arr = wd.astype(np.float32).copy()
        arr[:, 0] -= float(arr[:, 0].min())
        arr[-1, 2] = 1.0
        h = max(20.0, float(np.percentile(arr[:, 1], 90) - np.percentile(arr[:, 1], 10)))
        if idx > 0:
            cursor_x += h * float(rng.uniform(0.55, 1.15))
            arr[:, 1] += float(rng.uniform(-0.07, 0.07)) * h
        arr[:, 0] += cursor_x
        cursor_x = float(arr[:, 0].max())
        parts.append(arr)
    return np.concatenate(parts, axis=0)


def stitch_english_sentence_from_writer_chars(
    words: list[str],
    char_bank: dict[str, list[np.ndarray]],
    rng: np.random.Generator,
):
    """
    Assemble brand-new everyday English sentences using REAL human character strokes
    from a single writer (preserving BRUSH's shared baseline y≈100!).
    """
    parts = []
    out_words = []
    cursor_x = 0.0

    for wi, w in enumerate(words):
        if any(ch not in char_bank or len(char_bank[ch]) == 0 for ch in w):
            continue
        if wi > 0 and parts:
            cursor_x += float(rng.uniform(34.0, 68.0))  # Word space in BRUSH pixel scale (~65px line height)

        for ci, ch in enumerate(w):
            cands = char_bank[ch]
            c_draw = cands[int(rng.integers(0, len(cands)))].astype(np.float32).copy()
            c_draw[:, 0] -= float(c_draw[:, 0].min())
            c_draw[-1, 2] = 1.0
            if ci > 0:
                cursor_x += float(rng.uniform(2.5, 11.0))  # Inter-letter kerning
            c_draw[:, 0] += cursor_x
            c_draw[:, 1] += float(rng.uniform(-3.0, 3.0))  # Subtle baseline variation
            cursor_x = float(c_draw[:, 0].max())
            parts.append(c_draw)
        out_words.append(w)

    if not parts or not out_words:
        return None, None
    return np.concatenate(parts, axis=0), " ".join(out_words)


class PenTopV2TrainDataset(Dataset):
    def __init__(self, cache: dict, penpal_train: list, english_sentences: list[str], epoch_size: int = 40000, seed: int = 101):
        self.brush_phrases = list(cache["train_phrases"]) + list(cache.get("iam_train", []))
        self.penpal_phrases = list(penpal_train)
        self.english_sentences = list(english_sentences)
        self.words_by_writer = cache["train_words_by_writer"]
        self.chars_by_writer = cache["train_chars_by_writer"]
        self.common_words = cache["common_words"]
        # Filter writers with rich word & char coverage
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
        rng = np.random.default_rng(self.base_seed + self.epoch * 200003 + idx)
        r = rng.random()

        draw = None
        text = None

        if r < 0.28:
            # 28%: Original BRUSH full phrases (150 real human writers)
            p_idx = int(rng.integers(0, len(self.brush_phrases)))
            wid, text, draw_f16 = self.brush_phrases[p_idx]
            draw = draw_f16.astype(np.float32)
        elif r < 0.56 and self.penpal_phrases:
            # 28%: PenPal natural everyday English sentences (real smooth cursive/print strokes!)
            p_idx = int(rng.integers(0, len(self.penpal_phrases)))
            wid, text, draw_f16 = self.penpal_phrases[p_idx]
            draw = draw_f16.astype(np.float32)
        elif r < 0.80 and self.word_writers:
            # 24%: Same-writer random multi-word remix (78k sliced real human words, zero phrase memorization!)
            wid = self.word_writers[int(rng.integers(0, len(self.word_writers)))]
            bank = self.words_by_writer[wid]
            n_words = int(rng.integers(2, 5))
            picked_w = []
            picked_d = []
            total_len = 0
            for _ in range(n_words):
                w_txt, w_draw = bank[int(rng.integers(0, len(bank)))]
                if total_len + len(w_txt) + 1 > 34:
                    break
                picked_w.append(w_txt)
                picked_d.append(w_draw)
                total_len += len(w_txt) + 1
            if picked_w:
                draw = stitch_word_drawings(picked_d, rng)
                text = " ".join(picked_w)
        else:
            # 20%: Real grammatical English sentences (from IAM corpus + top 12k words) rendered
            # using REAL human sliced character strokes from a single writer!
            wid = self.char_writers[int(rng.integers(0, len(self.char_writers)))]
            cbank = self.chars_by_writer[wid]
            chosen = []
            if self.english_sentences and rng.random() < 0.65:
                # Pick a natural 2-5 word span from a real grammatical English sentence!
                sent = self.english_sentences[int(rng.integers(0, len(self.english_sentences)))]
                toks = [t for t in sent.split() if t]
                if toks:
                    s0 = int(rng.integers(0, len(toks)))
                    total_len = 0
                    for w in toks[s0 : s0 + 5]:
                        if total_len + len(w) + 1 > 30:
                            break
                        chosen.append(w)
                        total_len += len(w) + 1
            if not chosen:
                n_words = int(rng.integers(2, 5))
                total_len = 0
                for _ in range(n_words):
                    hi = 2500 if rng.random() < 0.70 else len(self.common_words)
                    w = self.common_words[int(rng.integers(0, hi))]
                    if total_len + len(w) + 1 > 30:
                        break
                    chosen.append(w)
                    total_len += len(w) + 1
            draw, text = stitch_english_sentence_from_writer_chars(chosen, cbank, rng)

        if draw is None or not text:
            return None

        feats, rdown = sample_to_v2_features(draw, rng, mode="train", step_ratio=0.19, max_steps=288)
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


class FixedEvalDataset(Dataset):
    def __init__(self, samples, mode: str = "val_clean", seed: int = 5001):
        self.samples = samples
        self.mode = mode
        self.base_seed = seed

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.base_seed + idx)
        _, text, draw_f16 = self.samples[idx]
        feats, rdown = sample_to_v2_features(
            draw_f16.astype(np.float32), rng, mode=self.mode, step_ratio=0.19, max_steps=288
        )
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


def build_heldout_everyday_english_eval(cache: dict, count: int = 300, seed: int = 7777):
    """Build 300 everyday English sentences written by completely held-out writers 150..169!"""
    rng = np.random.default_rng(seed)
    val_chars = cache["val_chars_by_writer"]
    writers = [w for w, b in val_chars.items() if len(b) >= 24]
    common = cache["common_words"][:2500]
    samples = []
    # Include the exact test phrases the user wrote in real clips (from unseen writers!)
    must_test = [
        "i want to run with you",
        "you are not cool",
        "i now am",
        "run up the hill",
        "track only the top",
        "never the paper",
        "the quick brown fox",
    ]
    for phrase in must_test:
        wid = writers[int(rng.integers(0, len(writers)))]
        d, txt = stitch_english_sentence_from_writer_chars(phrase.split(), val_chars[wid], rng)
        if d is not None:
            samples.append((wid, txt, d.astype(np.float16)))

    while len(samples) < count:
        wid = writers[int(rng.integers(0, len(writers)))]
        n_w = int(rng.integers(2, 5))
        chosen = [common[int(rng.integers(0, len(common)))] for _ in range(n_w)]
        if sum(len(w) for w in chosen) + n_w > 28:
            chosen = chosen[:2]
        d, txt = stitch_english_sentence_from_writer_chars(chosen, val_chars[wid], rng)
        if d is not None:
            samples.append((wid, txt, d.astype(np.float16)))
    return samples


def collate_batch(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    max_t = max(b[0].shape[0] for b in batch)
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
    return feats, pen_down, feat_lens, torch.cat(targets, dim=0), target_lens, texts


@torch.no_grad()
def evaluate(model, loader, device, lexicon=None, run_beam: bool = False):
    model.eval()
    refs, greedy_hyps, beam_hyps = [], [], []
    tp = fp = fn = 0
    for batch in loader:
        if batch is None:
            continue
        feats, pen_down, feat_lens, _, _, texts = batch
        log_probs, pen_prob = model(feats.to(device))
        lp_np = log_probs.cpu().numpy()
        pp_np = pen_prob.cpu().numpy()
        pt_np = pen_down[:, ::2].numpy()
        for i, txt in enumerate(texts):
            out_t = int((feat_lens[i].item() + 1) // 2)
            lp = lp_np[i, :out_t]
            refs.append(txt)
            greedy_hyps.append(greedy_ctc_decode(lp))
            if run_beam and lexicon is not None:
                beam_hyps.append(ctc_prefix_beam_search(lp, lexicon=lexicon, beam_width=14, lm_weight=0.50))
            p_pred = pp_np[i, :out_t] >= 0.5
            p_true = pt_np[i, :out_t] >= 0.5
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
        "samples": list(zip(refs[:7], greedy_hyps[:7], beam_hyps[:7] if beam_hyps else [""] * 7)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--epoch-size", type=int, default=36000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=320)
    parser.add_argument("--blocks", type=int, default=12)
    parser.add_argument("--lr", type=float, default=2.2e-3)
    parser.add_argument("--resume", type=str, default="", help="Resume weights from checkpoint for clean cooldown")
    parser.add_argument("--start-epoch", type=int, default=1)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = torch.load(DATA_CACHE, weights_only=False)

    penpal_train, penpal_val = [], []
    if PENPAL_CACHE.exists():
        pp = torch.load(PENPAL_CACHE, weights_only=False)
        penpal_train = pp.get("train", [])
        penpal_val = pp.get("val", [])

    english_sentences = []
    if ENGLISH_SENTENCES_TXT.exists():
        from model import normalize_target_text
        for ln in ENGLISH_SENTENCES_TXT.read_text(encoding="utf-8", errors="ignore").splitlines():
            n = normalize_target_text(ln)
            if len(n) >= 6:
                english_sentences.append(n)

    train_ds = PenTopV2TrainDataset(
        cache, penpal_train, english_sentences, epoch_size=args.epoch_size, seed=101
    )

    # Validation sets (all strictly held-out writers 150..169 + unseen PenPal authors!)
    val_all = cache["val_phrases"]
    train_texts_set = {t for _, t, _ in cache["train_phrases"]}
    val_unseen = [item for item in val_all if item[1] not in train_texts_set]
    val_english = build_heldout_everyday_english_eval(cache, count=300)
    val_penpal_sub = penpal_val[:400]

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_batch, drop_last=True)
    val_unseen_loader = DataLoader(FixedEvalDataset(val_unseen, "val_clean", 3001), batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_batch)
    val_eng_loader = DataLoader(FixedEvalDataset(val_english, "val_clean", 4001), batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_batch)
    val_noisy_loader = DataLoader(FixedEvalDataset(val_all[:600], "val_noisy", 5001), batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_batch)
    val_penpal_loader = (
        DataLoader(FixedEvalDataset(val_penpal_sub, "val_clean", 6501), batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_batch)
        if val_penpal_sub
        else None
    )

    model = PenTopCTCNet(
        in_features=IN_FEATURES,
        num_classes=NUM_CLASSES,
        hidden=args.hidden,
        num_blocks=args.blocks,
    ).to(device)
    best_score = 999.0
    if args.resume:
        r_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(r_ckpt["model_state"])
        print(f"Resumed weights cleanly from {args.resume} (ep {r_ckpt.get('epoch')})", flush=True)
        # Seed best_score from prior checkpoint so we never overwrite a better model
        if "val_clean_cer" in r_ckpt and "val_everyday_cer" in r_ckpt:
            best_score = (
                0.35 * float(r_ckpt["val_clean_cer"])
                + 0.25 * float(r_ckpt["val_everyday_cer"])
                + 0.25 * 5.0
                + 0.15 * float(r_ckpt.get("val_noisy_cer", 16.0))
            )
    params = count_parameters(model)
    print(
        f"Training PenTopCTCNet v2 on {device} | params={params:,} (h={args.hidden}, blocks={args.blocks}) | "
        f"epochs={args.epochs} x {args.epoch_size} | PenPal={len(penpal_train):,} | EngSents={len(english_sentences):,} | "
        f"val_unseen={len(val_unseen)} | val_everyday={len(val_english)} | val_penpal={len(val_penpal_sub)}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-4)
    total_steps = max(1, len(train_loader) * args.epochs)
    if args.resume:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=2e-5)
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.lr,
            total_steps=total_steps,
            pct_start=0.10,
            anneal_strategy="cos",
        )
    lexicon = WordLexicon(LEXICON_PATH) if LEXICON_PATH.exists() else None

    history = []
    t_start = time.time()

    for rel_ep in range(1, args.epochs + 1):
        epoch = args.start_epoch + rel_ep - 1
        ep_t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()

        run_loss = run_ctc = run_pen = 0.0
        steps = 0
        for batch in train_loader:
            if batch is None:
                continue
            feats, pen_down, feat_lens, targets_cat, target_lens, _ = batch
            feats_dev = feats.to(device)
            out_lens = (feat_lens + 1) // 2

            optimizer.zero_grad(set_to_none=True)
            log_probs, pen_prob = model(feats_dev)

            lp_ctc = log_probs.transpose(0, 1).to("cpu")
            ctc_loss = F.ctc_loss(lp_ctc, targets_cat, out_lens, target_lens, blank=0, zero_infinity=True)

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

            run_loss += float(loss.item())
            run_ctc += float(ctc_loss.item())
            run_pen += float(pen_loss.item())
            steps += 1
            # Flush Metal allocator periodically to prevent 8 GB MacBook swap buildup!
            if device.type == "mps" and steps % 40 == 0:
                torch.mps.empty_cache()

        ev_unseen = evaluate(model, val_unseen_loader, device)
        ev_eng = evaluate(model, val_eng_loader, device)
        ev_noisy = evaluate(model, val_noisy_loader, device)
        ev_pp = evaluate(model, val_penpal_loader, device) if val_penpal_loader else None
        ep_sec = time.time() - ep_t0

        # Composite generalization score: prioritize unseen phrases, everyday English & PenPal!
        pp_cer = ev_pp["greedy_cer"] if ev_pp else ev_unseen["greedy_cer"]
        gen_score = (
            0.35 * ev_unseen["greedy_cer"]
            + 0.25 * ev_eng["greedy_cer"]
            + 0.25 * pp_cer
            + 0.15 * ev_noisy["greedy_cer"]
        )
        history.append({
            "epoch": epoch,
            "loss": round(run_loss / max(1, steps), 4),
            "unseen_cer": round(ev_unseen["greedy_cer"], 2),
            "everyday_eng_cer": round(ev_eng["greedy_cer"], 2),
            "penpal_cer": round(pp_cer, 2) if ev_pp else None,
            "noisy_3d_cer": round(ev_noisy["greedy_cer"], 2),
            "pen_f1": round(ev_noisy["pen_f1"], 2),
            "sec": round(ep_sec, 1),
        })

        total_ep_display = args.start_epoch + args.epochs - 1
        pp_str = f" | PenPal CER={ev_pp['greedy_cer']:.2f}%" if ev_pp else ""
        print(
            f"Epoch {epoch:02d}/{total_ep_display} ({ep_sec:5.1f}s) | loss={run_loss/max(1,steps):.3f} | "
            f"Unseen-Phrase CER={ev_unseen['greedy_cer']:.2f}% | Everyday-Eng CER={ev_eng['greedy_cer']:.2f}%{pp_str} | "
            f"Noisy-3D CER={ev_noisy['greedy_cer']:.2f}% | PenF1={ev_noisy['pen_f1']:.1f}%",
            flush=True,
        )

        if gen_score < best_score:
            best_score = gen_score
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "hidden": args.hidden,
                    "num_blocks": args.blocks,
                    "epoch": epoch,
                    "val_clean_cer": ev_unseen["greedy_cer"],
                    "val_everyday_cer": ev_eng["greedy_cer"],
                    "val_noisy_cer": ev_noisy["greedy_cer"],
                    "pen_f1": ev_noisy["pen_f1"],
                    "version": "v2",
                },
                CKPT_DIR / "pentop_ctc_v2_best.pt",
            )
            if epoch == 1 or epoch % 5 == 0 or epoch == total_ep_display:
                for r, g, _ in ev_eng["samples"][:4]:
                    print(f"    eng ref={r!r:24s} -> greedy={g!r}", flush=True)

        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # Final full beam-search evaluation on best checkpoint!
    best_ckpt = torch.load(CKPT_DIR / "pentop_ctc_v2_best.pt", weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    val_all_loader = DataLoader(FixedEvalDataset(val_all, "val_clean", 6001), batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_batch)

    f_all = evaluate(model, val_all_loader, device, lexicon=lexicon, run_beam=True)
    f_unseen = evaluate(model, val_unseen_loader, device, lexicon=lexicon, run_beam=True)
    f_eng = evaluate(model, val_eng_loader, device, lexicon=lexicon, run_beam=True)
    f_noisy = evaluate(model, val_noisy_loader, device, lexicon=lexicon, run_beam=True)

    summary = {
        "version": "v2",
        "total_minutes": round((time.time() - t_start) / 60.0, 2),
        "best_epoch": best_ckpt["epoch"],
        "params": params,
        "hidden": args.hidden,
        "num_blocks": args.blocks,
        "held_out_all": {k: round(v, 2) for k, v in f_all.items() if k != "samples" and v is not None},
        "held_out_unseen_phrases": {
            **{k: round(v, 2) for k, v in f_unseen.items() if k != "samples" and v is not None},
            "samples": f_unseen["samples"],
        },
        "held_out_everyday_english": {
            **{k: round(v, 2) for k, v in f_eng.items() if k != "samples" and v is not None},
            "samples": f_eng["samples"],
        },
        "held_out_noisy_3d": {k: round(v, 2) for k, v in f_noisy.items() if k != "samples" and v is not None},
        "history": history,
    }
    (CKPT_DIR / "training_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== V2 TRAINING COMPLETE ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
