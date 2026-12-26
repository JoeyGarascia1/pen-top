#!/usr/bin/env python3
"""Export a v4 checkpoint (or, with --random JSON, an untrained network) to ONNX with FP16-stored weights.

The graph has the same input and outputs as v3 and detects padding itself, so the browser code is unchanged.
  python3 ml/export_v4.py --ckpt runs/v4/best.pt --out models/pentop-ctc.onnx
"""
import argparse, json, time
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, torch
from export_onnx import convert_weights_to_fp16_storage
from model import VOCAB
from model_v4 import ConfigV4, ExportV4, PenTopV4


def export(net, path, steps=288):
    path = Path(path); tmp = path.with_suffix(".fp32.onnx")
    g = ExportV4(net.cpu()).eval()      # eval() on the wrapper: export() restores the wrapper's mode on every submodule
    torch.onnx.export(g, (torch.randn(1, steps, net.cfg.in_features),), str(tmp), input_names=["features"], output_names=["log_probs", "pen_prob"],
                      dynamic_axes={"features": {1: "time"}, "log_probs": {1: "out_time"}, "pen_prob": {1: "out_time"}},
                      opset_version=17, dynamo=False)
    convert_weights_to_fp16_storage(tmp, path); tmp.unlink()
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for t in (61, 150, steps):                             # parity, alone and padded
        x = np.random.default_rng(t).normal(size=(1, t, net.cfg.in_features)).astype(np.float32)
        with torch.no_grad():
            want = net(torch.from_numpy(x))[0][0].numpy()
        for pad in (t, steps):
            y = np.zeros((1, pad, x.shape[2]), np.float32); y[:, :t] = x
            worst = max(worst, float(np.abs(s.run(["log_probs"], {"features": y})[0][0, :(t + 1) // 2] - want).max()))
    return dict(mb=round(path.stat().st_size / 2**20, 2), params=sum(p.numel() for p in net.parameters()), max_diff=round(worst, 4),
                ops=sorted({n.op_type for n in onnx.load(str(path)).graph.node}))


def bench(path, steps=288, feats=11):
    r = {}
    for th in (1, 4):
        o = ort.SessionOptions(); o.intra_op_num_threads = th
        s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        for t in (160, steps):
            x = np.random.default_rng(0).normal(size=(1, t, feats)).astype(np.float32); ts = []
            for _ in range(25):
                a = time.perf_counter(); s.run(None, {"features": x}); ts.append(time.perf_counter() - a)
            r[f"{th}thr_T{t}_ms"] = round(1000 * float(np.median(ts[5:])), 1)
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--ckpt"); a.add_argument("--random"); a.add_argument("--out", required=True)
    a.add_argument("--steps", type=int, default=288); a.add_argument("--step-ratio", type=float, default=0.19)
    a.add_argument("--version", type=str, default="v4"); a = a.parse_args()
    if a.random is not None:
        net, meta = PenTopV4(ConfigV4(**json.loads(a.random))), {}
    else:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        net = PenTopV4(ck["config"]); net.load_state_dict(ck["model_state"]); meta = dict(epoch=ck.get("epoch"), dev=ck.get("dev"))
    r = export(net, a.out, a.steps); print(json.dumps({**r, **bench(a.out, a.steps, net.cfg.in_features)}))
    n_attn = net.cfg.tail_layers + len(net.cfg.interleave_attn or ())
    tags = [f"{net.cfg.blocks}-Conv"]
    if net.cfg.sc_ctc:
        tags.append("SC-CTC")
    if n_attn:
        tags.append(f"{n_attn}-{'RoPE-' if net.cfg.rope else ''}{net.cfg.tail.title()}")
    if net.cfg.norm == "ln":
        tags.append("LN")
    arch = " + ".join(tags)
    meta_path = Path(a.out).with_name(Path(a.out).stem + "-meta.json")
    if meta_path.exists():                                 # tuned beam settings belong to the model slot: keep them across exports
        old = json.loads(meta_path.read_text()); meta.update({k: old[k] for k in ("decoder", "both", "minScorePerChar") if k in old})
    meta_path.write_text(json.dumps(dict(
        modelFile=f"models/{Path(a.out).name}", version=a.version, architecture=arch, params=r["params"],
        quantized="FP16-WASM-FP32", vocab=VOCAB, inFeatures=net.cfg.in_features,
        stepRatio=a.step_ratio, maxSteps=a.steps, padSteps=0, sizeMB=r["mb"], maxOnnxParityDiff=r["max_diff"], **meta), indent=2))
