"""PenTop v4 training physics (one camera) with slower writing, more lean, slow tracker drift and real hand motion (hand_motion.py).

  python3 ml/train_v4.py --out runs/v4r --minutes 60 --sim plug_v4r --data loader_v4 --model '{"tail":"attn","tail_layers":2}' --warm ml/checkpoints/pentop_ctc_v4_best.pt
"""
import os
import numpy as np
import pentop_physics_v4 as PH
from features_v4 import F_V4, extract_v4
from hand_motion import motion_options
from pentop_physics_v2 import apply_spec_augment

IN_FEATURES, MAX_STEPS = F_V4, int(os.environ.get("PENTOP_V4_STEPS", "448"))
DRIFT = (.5, 1.2, .3, .6)                                                  # px across, px along the barrel, degrees, seconds
TIMING = dict(slow=2.6, dwell=.07, uneven=.5, lean=1.15, drift=DRIFT)      # about 0.6 s per letter
MOTION = dict(h=4.6, pen=140., lift=2.8, xs=1., rho=.75, rhoy=.75, rhoz=1., turn=.4, hand="between", creep=.1, lx=.35, ly=.48,   # middle of the training ranges
              sec=.5, profile=.8, pause=.05, uneven=.3, wander=.4, jump=.2, reach=7., reach_y=.5, reach_z=2.5, travel=.22, back=.4)
SHARES = dict(old=.20, wide=.25, motion=.55)                               # v4 physics as shipped / wider timing / that plus hand motion
EVAL_VIEWS = [("slide", dict(hand="sliding"), True), ("planted", dict(hand="planted"), True), ("planted-wild", dict(hand="planted", wild=True), False),
              ("user", dict(hand="planted", opt=TIMING), True), ("motion", dict(opt=dict(motion=MOTION, drift=DRIFT)), True),
              ("motion-flat", dict(opt=dict(motion=MOTION, drift=DRIFT), phi_deg=-25.), True)]


def _features(draw, rng, clean, hand=None, opt=None, train=False, **kw):
    r = PH.simulate_tracker(np.asarray(draw, np.float32), rng, clean=clean, hand=hand, opt=opt, **kw)
    P = PH.browser_points(r[0], r[1]) if r is not None else None
    if P is None: return None
    f = extract_v4(P["xy"], P["t"], P["u"], y_gain=r[1]["yGain"], max_steps=MAX_STEPS, flat=bool(r[1]["invertY"]))
    if f is None: return None
    return apply_spec_augment(np.asarray(f, np.float32), rng) if train else np.asarray(f, np.float32)


def eval_sample(draw, seed, hand="planted", wild=False, opt=None, phi_deg=None):
    return _features(draw, np.random.default_rng(seed), not wild, hand, opt, phi_deg=phi_deg)


def draw_options(rng, motion=False):
    o = {}
    if motion: o["motion"] = motion_options(rng, height=4.5)
    else:
        if rng.random() < .8: o.update(slow=float(np.exp(rng.uniform(0, 1.3))), dwell=float(rng.uniform(0, .13)), uneven=float(rng.uniform(0, .8)))
        if rng.random() < .8: o["lean"] = float(rng.uniform(.9, 1.35))
    if rng.random() < .6: o["drift"] = (float(min(2.5, abs(rng.normal(0, .8)))), float(min(6., abs(rng.normal(0, 2.)))), float(min(1.2, abs(rng.normal(0, .4)))), float(np.exp(rng.uniform(np.log(.2), np.log(2.)))))
    return o


def train_sample(draw, rng):
    r = rng.random(); o = {} if r < SHARES["old"] else draw_options(rng, motion=r >= SHARES["old"] + SHARES["wide"])
    f = _features(draw, rng, False, opt=o, train=True)
    return None if f is None else (f, None)
