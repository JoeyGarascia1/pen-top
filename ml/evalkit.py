"""Shared accuracy harness. Tune on split="dev" only. split="test" is sealed for the final comparison.

geometry="oracle": nib = top + L * (foreshortened 3D shaft)  -> what v3 was trained and scored on
geometry="live"  : nib = top + L * (unit 2D shaft direction) -> what js/kinematics.js really computes
"""
import inspect, sys, time
from pathlib import Path
import numpy as np, torch
sys.dont_write_bytecode = True
ML = Path(__file__).resolve().parent
sys.path.insert(0, str(ML))
import pentop_physics_v3 as P3
from pentop_physics_v2 import strokes_to_3d_nib_trajectory
from model import greedy_ctc_decode
from beam_search import WordLexicon, ctc_prefix_beam_search, compute_cer_wer
from train_v2 import stitch_english_sentence_from_writer_chars

# Same simulator source as v3, with one line switchable to the geometry the browser uses.
_src = inspect.getsource(P3.simulate_3d_pentop_v3)
_a = "    rec_x = cam_tx + L_est * meas_dx\n    rec_y = (cam_ty + L_est * meas_dy) * y_gain_est\n"
assert _a in _src
_b = ("    L2 = L_est * float(np.median(sh_mag))\n"
      "    rec_x = cam_tx + L2 * unit_sh_x\n    rec_y = (cam_ty + L2 * unit_sh_y) * y_gain_est\n")
_ns = dict(P3.__dict__)
exec(_src.replace(_a, _b).replace("def simulate_3d_pentop_v3", "def simulate_live"), _ns)
SIM = {"oracle": P3.simulate_3d_pentop_v3, "live": _ns["simulate_live"]}

def features(draw, seed, geometry="live", lever=1.0, wild=False, step_ratio=0.19, max_steps=288, finger=None):
    """wild=False: fixed 45 deg camera. wild=True: random camera, hand, fps and tracking noise."""
    rng = np.random.default_rng(seed)
    nib = strokes_to_3d_nib_trajectory(np.asarray(draw, np.float32), rng, augment=wild)
    if nib is None: return None
    xyz, t, down, h = nib
    xy, tc, sh, dc = SIM[geometry](xyz, t, down, h, rng, mode="train" if wild else "val_clean",
                                   fixed_lever_mult=lever, fixed_finger_blend=finger)
    f, _ = P3.extract_11ch_features(xy, tc, sh, dc, step_ratio=step_ratio, max_steps=max_steps)
    return f

def load_sets(split="dev"):
    """dev = writers 150-159, test = writers 160-169. PenPal's two held-out styles are split one each."""
    c = torch.load(ML / "data/v2_dataset.pt", weights_only=False)
    ids = range(150, 160) if split == "dev" else range(160, 170)
    seen = {t for _, t, _ in c["train_phrases"]}
    val = [s for s in c["val_phrases"] if s[0] in ids]
    out = {"new_phrases": [s for s in val if s[1] not in seen],
           "seen_phrases": [s for s in val if s[1] in seen][:150]}
    rng = np.random.default_rng(11 if split == "dev" else 22)
    bank = {w: b for w, b in c["val_chars_by_writer"].items() if w in ids and len(b) >= 24}
    ws = sorted(bank); common = c["common_words"][:2500]; ev = []
    while len(ev) < 150:
        w = ws[int(rng.integers(len(ws)))]
        d, t = stitch_english_sentence_from_writer_chars([common[int(rng.integers(len(common)))] for _ in range(int(rng.integers(2, 5)))], bank[w], rng)
        if d is not None and len(t) <= 34: ev.append((w, t, d.astype(np.float16)))
    out["everyday_stitched"] = ev
    pp = torch.load(ML / "data/penpal_prepared.pt", weights_only=False)["val"]
    st = sorted({s[0] for s in pp})
    out["penpal"] = [s for s in pp if s[0] == st[0 if split == "dev" else 1]][:150]
    return out

LEX = None
def lexicon():
    global LEX
    if LEX is None: LEX = WordLexicon(ML.parent / "models/lexicon-50k.json")
    return LEX

def onnx_model(path=None, threads=4):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    s = ort.InferenceSession(str(path or ML.parent / "models/pentop-ctc.onnx"), o, providers=["CPUExecutionProvider"])
    def run(f):
        T = max(288, len(f)); T += T % 2
        x = np.zeros((1, T, f.shape[1]), np.float32); x[0, :len(f)] = f
        return s.run(["log_probs"], {"features": x})[0][0, :(len(f) + 1) // 2]
    return run

def logits(run, samples, seed=9000, **kw):
    out = []
    for i, (_, t, d) in enumerate(samples):
        f = features(d, seed + i, **kw)
        if f is not None: out.append((t, run(f)))
    return out

def score(lps, beam=True, **bk):
    r = [t for t, _ in lps]; g = [greedy_ctc_decode(l) for _, l in lps]
    res = dict(n=len(r), greedy=tuple(round(v, 2) for v in compute_cer_wer(r, g)))
    if beam:
        b = [ctc_prefix_beam_search(l, lexicon=lexicon(), **bk) for _, l in lps]
        res["beam"] = tuple(round(v, 2) for v in compute_cer_wer(r, b))
    return res

if __name__ == "__main__":
    run = onnx_model(); S = load_sets("dev")
    print({k: len(v) for k, v in S.items()}, flush=True)
    for name in S:
        for wild in (False, True):
            for geo, lev in (("oracle", 1.0), ("live", 1.0), ("live", 0.5), ("live", 0.0)):
                t0 = time.time()
                print(f"{name:18s} {'wild' if wild else 'std ':4s} {geo:6s} L={lev:.1f} {score(logits(run, S[name], geometry=geo, lever=lev, wild=wild), beam=(name=='new_phrases'))}  {time.time()-t0:.0f}s", flush=True)
