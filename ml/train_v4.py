#!/usr/bin/env python3
"""PenTop v4 trainer: resumable, scored on dev writers in LIVE geometry after every epoch, for a sliding and a planted hand.

  python3 ml/loader_v4.py --prepare                         # once
  python3 ml/train_v4.py --out runs/v4 --minutes 180        # re-run the same command to resume

Plug-ins: --sim MODULE (simulator + features, see sim_live.py) and --data MODULE (line generator, see loader_v4.py).
Loss: CTC + inter * CTC(middle layer) + pen * pen-down [+ cr * consistency between two masked copies].
Weights are averaged (EMA). Both raw and averaged weights are scored; the averaged ones are saved as best.pt.
Sealed test writers are never read here: the packed index holds dev lines only.
"""
import argparse, importlib, json, math, os, pickle, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))
import loader_v4
from beam_search import compute_cer_wer
from model import CHARS, greedy_ctc_decode
from model_v4 import ConfigV4, PenTopV4, save_dict, warm_start

clock = time.monotonic            # does not advance while a Mac sleeps, so --minutes means minutes of work


def dev_features(sim, most=0):
    dev = pickle.load(open(loader_v4.PACKED / "index.pkl", "rb"))["dev"]
    out = {}
    for view, kw, _ in sim.EVAL_VIEWS:
        for name, rows in dev.items():                     # same seeds as evalkit.logits
            rows = rows[:most] if most else rows
            fs = [(t, sim.eval_sample(d, 9000 + i, **kw)) for i, (t, d) in enumerate(rows)]
            out[view, name] = [(t, f) for t, f in fs if f is not None]
    return out


@torch.no_grad()
def predict(net, feats, device, width, batch=32):
    """Log-probabilities for a list of feature arrays, at one fixed batch shape."""
    net.eval()
    order, out = np.argsort([len(f) for f in feats]), [None] * len(feats)
    for s in range(0, len(order), batch):
        ids = order[s:s + batch]
        x = np.zeros((batch, width, feats[0].shape[1]), np.float32); n = np.ones(batch, np.int64)
        for j, i in enumerate(ids):
            f = feats[i][:width]; x[j, :len(f)] = f; n[j] = len(f)
        lp = net(torch.from_numpy(x).to(device), torch.from_numpy(n).to(device))[0].cpu().numpy()
        for j, i in enumerate(ids):
            out[i] = lp[j, :(n[j] + 1) // 2]
    return out


def evaluate(net, dev, device, width, chosen):
    """CER and WER per condition and set. score = mean over the chosen conditions of their mean CER."""
    r = {}
    eval_bs = 16 if width > 448 else 32
    for (view, name), rows in dev.items():
        hyp = [greedy_ctc_decode(l) for l in predict(net, [f for _, f in rows], device, width, batch=eval_bs)]
        cer, wer = compute_cer_wer([t for t, _ in rows], hyp)
        r[f"{view}/{name}"] = (round(cer, 2), round(wer, 2))
    for view in dict.fromkeys(v for v, _ in dev):          # phrases whose text was seen in training do not count
        r[f"{view}/mean"] = round(float(np.mean([r[f"{v}/{n}"][0] for v, n in dev if v == view and n != "seen_phrases"])), 2)
    r["score"] = round(float(np.mean([r[f"{v}/mean"] for v in chosen])), 2)
    return r


def table(r):
    views = [k[:-5] for k in r if k.endswith("/mean")]
    return "\n".join(f"      {v:13s} mean CER {r[v + '/mean']:5.1f} | " + ", ".join(
        f"{k.split('/')[1]} {x[0]:.1f}/{x[1]:.1f}" for k, x in r.items() if k.startswith(v + "/") and not k.endswith("/mean")) for v in views)


def lr_at(p, warm, final):
    return p / warm if p < warm else final + (1 - final) * 0.5 * (1 + math.cos(math.pi * min(1.0, (p - warm) / (1 - warm))))


def time_mask(x, lengths, share, span):
    """Blank random spans (input frames) proportional to each sample's actual length L (not padded width T).
    Used to make the two copies of a line differ for --cr (or with --always-mask)."""
    if share <= 0.0 or span <= 0:
        return x
    B, T, _ = x.shape
    lens = lengths.detach().cpu().clamp(min=0)
    nb = torch.where(
        lens > 0,
        torch.clamp((lens.float() * share / span).round().long(), min=1),
        torch.zeros_like(lens),
    )
    max_n = int(nb.max().item())
    if max_n <= 0:
        return x
    max_start = torch.clamp(lens - span + 1, min=1)
    start = (torch.rand(B, max_n) * max_start[:, None]).long()
    active = torch.arange(max_n)[None, :] < nb[:, None]
    t = torch.arange(T)[None, None, :]
    hide = (active[:, :, None] & (t >= start[:, :, None]) & (t < start[:, :, None] + span)).any(1)
    return x * (~hide).to(x.device).to(x.dtype)[..., None]


def stereo_cam_occlude(x, lengths, p=0.5):
    """Simulate a random 1-camera occlusion span on stereo channels (9:z/H, 10:dz/H, 11:soft_pen_down=0.5,
    and 17:stereo_quality=0.0 for 18-ch v5 stereo). Only modifies valid frames (< lengths) so zero-padding stays untouched."""
    if x.shape[-1] < 12:
        return x
    B, T, F_dim = x.shape
    out = x.clone()
    lens = lengths.cpu().tolist()
    for b in range(B):
        L = int(lens[b])
        if L < 24 or torch.rand(1).item() >= p:
            continue
        span = int(torch.randint(6, min(28, max(7, L // 4)), (1,)).item())
        s0 = int(torch.randint(0, max(1, L - span), (1,)).item())
        s1 = min(L, s0 + span)
        out[b, s0:s1, 9] = 0.0
        out[b, s0:s1, 10] = 0.0
        out[b, s0:s1, 11] = 0.5
        if F_dim >= 18:
            out[b, s0:s1, 17] = 0.0
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True); a.add_argument("--minutes", type=float, default=0); a.add_argument("--samples", type=int, default=0)
    a.add_argument("--epoch-samples", type=int, default=20000); a.add_argument("--frames", type=int, default=13824, help="frames per batch (lines x width)")
    a.add_argument("--accum", type=int, default=1, help="gradient accumulation micro-batches per optimizer step")
    a.add_argument("--min-batch", type=int, default=4, help="minimum batch size per length bucket (forwarded to loader_v4.Stream)")
    a.add_argument("--workers", type=int, default=2); a.add_argument("--sim", default="sim_live"); a.add_argument("--data", default="loader_v4")
    a.add_argument("--lr", type=float, default=1e-3); a.add_argument("--wd", type=float, default=1e-2); a.add_argument("--warmup", type=float, default=0.08)
    a.add_argument("--final-lr", type=float, default=0.02); a.add_argument("--clip", type=float, default=1.5); a.add_argument("--ema", type=float, default=0.999)
    a.add_argument("--inter", type=float, default=0.3); a.add_argument("--pen", type=float, default=0.3)
    a.add_argument("--smooth", type=float, default=0.0, help="label smoothing: KL to uniform over characters")
    a.add_argument("--cr", type=float, default=0.0, help="consistency weight (CR-CTC uses 0.2); doubles the cost of a line")
    a.add_argument("--mask-share", type=float, default=0.16, help="fraction of input frames masked by time_mask")
    a.add_argument("--mask-span", type=int, default=8, help="span width in input frames for time_mask")
    a.add_argument("--always-mask", action="store_true", help="apply time_mask even when --cr 0")
    a.add_argument("--model", default="{}", help="JSON overrides for ConfigV4"); a.add_argument("--warm", default=str(ML / "checkpoints/pentop_ctc_v3_best.pt"))
    a.add_argument("--dev-lines", type=int, default=0, help="score at most this many dev lines per set and view (0 = all)")
    a.add_argument("--stretch", type=float, default=0, help="stop cleanly after this many minutes; run the same command again to continue")
    a.add_argument("--save-every", type=float, default=3.0, help="minutes between last.pt saves"); a.add_argument("--mem", type=float, default=0.6)
    a.add_argument("--log-every", type=float, default=30.0, help="seconds")
    a.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a.add_argument("--seed", type=int, default=1); a.add_argument("--fresh", action="store_true"); a.add_argument("--eval-epochs", type=int, default=1)
    a = a.parse_args()
    assert a.minutes or a.samples, "give --minutes or --samples"
    assert a.accum >= 1, "--accum must be >= 1"
    assert a.min_batch >= 1, "--min-batch must be >= 1"
    assert 0.0 <= a.mask_share < 1.0, "--mask-share must be in [0, 1)"
    assert a.mask_span >= 1, "--mask-span must be >= 1"
    assert CHARS == loader_v4.CHARS
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    if device.type == "mps":
        torch.mps.set_per_process_memory_fraction(a.mem)    # fail loudly instead of swapping an 8 GB Mac
    torch.manual_seed(a.seed)
    sim = importlib.import_module(a.sim); width = loader_v4.widths(sim.MAX_STEPS)[-1]

    cfg = ConfigV4(**{"in_features": sim.IN_FEATURES, **json.loads(a.model)})
    net = PenTopV4(cfg)
    st = dict(step=0, samples=0, elapsed=0.0, epoch=0, best=1e9, history=[])
    last = out / "last.pt"; ck = None
    if last.exists() and not a.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net = PenTopV4(ck["config"]); net.load_state_dict(ck["model_state"]); st = ck["st"]
        print(f"resumed at {st['samples']} lines, {st['elapsed'] / 60:.1f} min", flush=True)
    elif a.warm and Path(a.warm).exists():
        print("warm start:", warm_start(net, torch.load(a.warm, map_location="cpu", weights_only=False)["model_state"]), "tensors from", Path(a.warm).name)
    net.to(device)
    ema = PenTopV4(net.cfg).to(device); ema.load_state_dict(ck["ema"] if ck else net.state_dict()); ema.requires_grad_(False)
    decay = [p for p in net.parameters() if p.ndim > 1]; plain = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": plain, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98))
    if ck:
        opt.load_state_dict(ck["opt"])
    e_f = [v for v in ema.state_dict().values() if v.is_floating_point()]
    n_f = [v for v in net.state_dict().values() if v.is_floating_point()]
    del ck

    def save(path, model, **kw):
        torch.save(save_dict(model, args=vars(a), **kw), str(path) + ".tmp"); os.replace(str(path) + ".tmp", path)

    def checkpoint():
        save(last, net, ema={k: v.cpu() for k, v in ema.state_dict().items()}, opt=opt.state_dict(), st=st)

    dev = dev_features(sim, a.dev_lines); chosen = [v for v, _, use in sim.EVAL_VIEWS if use]
    print(f"{device} params={sum(p.numel() for p in net.parameters()):,} cfg={net.cfg}\nargs={vars(a)}", flush=True)
    data = loader_v4.Stream(a.sim, a.data, a.seed + 7919 * st["step"], a.frames, a.workers, min_batch=a.min_batch)
    base, t0, t_save = st["elapsed"], clock(), clock()
    ep_t, ep_n, wait, losses = clock(), 0, 0.0, []
    per_width, t_log = {}, clock()                         # step time by batch width, to spot swapping or slow shapes
    progress = lambda: max(st["elapsed"] / 60 / a.minutes if a.minutes else 0.0, st["samples"] / a.samples if a.samples else 0.0)
    micro, accum_finite = 0, True

    def finish_step(n_micro):
        nonlocal micro, accum_finite
        if n_micro <= 0:
            return
        if accum_finite:
            if n_micro != a.accum:
                scale = a.accum / n_micro
                with torch.no_grad():
                    for p in net.parameters():
                        if p.grad is not None:
                            p.grad.mul_(scale)
            for g in opt.param_groups:
                g["lr"] = a.lr * lr_at(progress(), a.warmup, a.final_lr)
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
            if math.isfinite(float(gn)):
                opt.step()
                d = min(a.ema, (1 + st["step"]) / (10 + st["step"]))
                with torch.no_grad():
                    torch._foreach_lerp_(e_f, n_f, 1 - d)
        opt.zero_grad(set_to_none=True)
        st["step"] += 1
        micro = 0
        accum_finite = True
        if device.type == "mps" and st["step"] % 25 == 0:
            torch.mps.empty_cache()

    try:
        while progress() < 1.0 and not (a.stretch and clock() - t0 > a.stretch * 60):
            w0 = clock(); x, n, pen, tg, tl = data.next(); wait += clock() - w0
            net.train()
            if micro == 0:
                opt.zero_grad(set_to_none=True)
                accum_finite = True
            x, n, pen, tg, tl = map(torch.from_numpy, (x, n, pen, tg, tl))
            ol, B = (n + 1) // 2, len(n)
            xd, nd = x.to(device), n.to(device)
            if a.cr:
                v1 = time_mask(xd, n, a.mask_share, a.mask_span)
                v2 = time_mask(xd, n, a.mask_share, a.mask_span)
                if xd.shape[-1] >= 12:
                    if torch.rand(1).item() < 0.5:
                        v1 = stereo_cam_occlude(v1, n, p=0.5)
                    else:
                        v2 = stereo_cam_occlude(v2, n, p=0.5)
                xd = torch.cat([v1, v2]); nd = nd.repeat(2)
                pen, ol, tl, tg = pen.repeat(2, 1), ol.repeat(2), tl.repeat(2), tg.repeat(2)
            elif a.always_mask and a.mask_share > 0.0:
                xd = time_mask(xd, n, a.mask_share, a.mask_span)
            out_net = net(xd, nd, True)
            aux_dict = None
            if len(out_net) == 4:
                lp, pp, inter, aux_dict = out_net
            else:
                lp, pp, inter = out_net
            mask = (torch.arange(lp.shape[1])[None] < ol[:, None]).float().to(device)
            ctc = lambda p: F.ctc_loss(p.transpose(0, 1).to("cpu"), tg, ol, tl, zero_infinity=True).to(device)
            loss = main_ctc = ctc(lp)
            if a.inter and inter is not None:
                if isinstance(inter, (list, tuple)):
                    taps = [p_i for p_i in inter if p_i is not None]
                    if taps:
                        inter_loss = sum(ctc(p_i) for p_i in taps) / len(taps)
                        loss = (1 - a.inter) * loss + a.inter * inter_loss
                else:
                    loss = (1 - a.inter) * loss + a.inter * ctc(inter)
            pd = pen.to(device); pm = mask * (pd >= 0)
            loss = loss + a.pen * (F.binary_cross_entropy_with_logits(pp, pd.clamp(min=0), reduction="none") * pm).sum() / pm.sum().clamp(min=1)
            if isinstance(aux_dict, dict):
                for aux_val in aux_dict.values():
                    if torch.is_tensor(aux_val) and aux_val.ndim == 0:
                        loss = loss + aux_val.to(device)
            if a.smooth:
                loss = loss - a.smooth * (lp.mean(-1) * mask).sum() / mask.sum()
            if a.cr:
                p, q = lp[:B], lp[B:]
                kl = (q.detach().exp() * (q.detach() - p) + p.detach().exp() * (p.detach() - q)).sum(-1)
                loss = loss + a.cr * 0.5 * (kl * mask[:B]).sum() / tl[:B].sum().clamp(min=1).to(device)
            v = float(main_ctc.detach())
            lv = float(loss.detach())
            if math.isfinite(v) and math.isfinite(lv):
                (loss if a.accum == 1 else loss / a.accum).backward()
                losses.append(v)
            else:
                accum_finite = False
            del xd, nd, out_net, lp, pp, inter, aux_dict, loss, main_ctc
            micro += 1
            st["samples"] += B; ep_n += B; st["elapsed"] = base + clock() - t0
            q = per_width.setdefault(x.shape[1], []); q.append(clock() - w0)
            done = progress() >= 1.0
            stop_stretch = bool(a.stretch and clock() - t0 > a.stretch * 60)
            if micro >= a.accum or done or stop_stretch:
                finish_step(micro)
            if clock() - t_log > a.log_every:
                gb = f" metal {torch.mps.driver_allocated_memory() / 1e9:.2f} GB" if device.type == "mps" else ""
                ctc_m = float(np.mean(losses[-40:])) if losses else float("nan")
                lbl = "ms/step" if a.accum == 1 else f"ms/micro(x{a.accum})"
                print(f"  {st['elapsed'] / 60:5.1f} min, {st['samples']} lines, step {st['step']}, ctc {ctc_m:.2f}, {lbl} by width "
                      + str({k: round(1000 * float(np.median(v))) for k, v in sorted(per_width.items())}) + gb, flush=True)
                per_width, t_log = {}, clock()
            if micro == 0 and (st["samples"] >= (st["epoch"] + 1) * a.epoch_samples or done):
                st["epoch"] += 1
                sec = max(1e-6, clock() - ep_t)
                ctc_ep = round(float(np.mean(losses)), 3) if losses else float("nan")
                row = dict(epoch=st["epoch"], step=st["step"], samples=st["samples"], min=round(st["elapsed"] / 60, 2), ctc=ctc_ep,
                           lines_per_s=round(ep_n / sec, 1), data_wait_s=round(wait, 1))
                if done or st["epoch"] % a.eval_epochs == 0:
                    if device.type == "mps":
                        torch.mps.empty_cache()
                    row["raw"], row["ema"] = evaluate(net, dev, device, width, chosen), evaluate(ema, dev, device, width, chosen)
                    if row["ema"]["score"] < st["best"]:
                        st["best"] = row["ema"]["score"]; save(out / "best.pt", ema, epoch=st["epoch"], dev=row["ema"])
                st["history"].append(row)
                print(json.dumps({k: v for k, v in row.items() if k not in ("raw", "ema")}), flush=True)
                if "ema" in row:
                    print(f"      dev score (mean of {' and '.join(chosen)}): EMA {row['ema']['score']}, raw {row['raw']['score']}\n{table(row['ema'])}", flush=True)
                (out / "history.json").write_text(json.dumps(st["history"], indent=1))
                checkpoint(); t_save = clock()
                ep_t, ep_n, wait, losses = clock(), 0, 0.0, []
            elif micro == 0 and clock() - t_save > a.save_every * 60:
                checkpoint(); t_save = clock()
        if micro > 0:
            finish_step(micro)
        if progress() < 1.0:
            checkpoint(); print(f"paused at {st['elapsed'] / 60:.1f} of {a.minutes:g} min; run again to continue", flush=True)
    finally:
        data.close()
    if st["best"] < 1e9: print("best dev score", st["best"], "->", out / "best.pt")


if __name__ == "__main__":
    main()
