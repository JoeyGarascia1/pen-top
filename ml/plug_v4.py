"""Adapter: 1_physics simulator + 2_features extractor + 4_data generator, as one --sim and --data plug-in.

Needs pentop_physics_v4.py, features_v4.py and data_v4.py (with its data file) next to this file:
  python3 ml/train_v4.py --out runs/v4 --minutes 180 --sim plug_v4 --data plug_v4 --model '{"tail":"lstm"}'
PENTOP_FEATURES=v3 keeps the 11 v3 features, so that only the physics changes.
Written against the teammates' files as of 24 Dec 10:12; they were still changing, so run probes/plugtest.py after copying.
"""
import os
import numpy as np
import pentop_physics_v4 as PH
from pentop_physics_v2 import apply_spec_augment

V3 = os.environ.get("PENTOP_FEATURES", "v4") == "v3"
if V3:
    IN_FEATURES, MAX_STEPS = 11, 288
else:
    from features_v4 import F_V4, extract_v4
    IN_FEATURES, MAX_STEPS = F_V4, 448

# Fixed mid pose for the two conditions that choose the checkpoint; random pose and hand are only reported.
EVAL_VIEWS = [("slide", dict(hand="sliding"), True), ("planted", dict(hand="planted"), True),
              ("slide-wild", dict(hand="sliding", wild=True), False), ("planted-wild", dict(hand="planted", wild=True), False)]


def _features(draw, rng, mode, hand=None):
    """hand=None draws the hand motion from pentop_physics_v4.HAND_MIX. Returns (features, pen_down or None)."""
    if V3:
        return PH.sample_to_v4_features(draw, rng, mode=mode, max_steps=MAX_STEPS, hand=hand)
    r = PH.simulate_tracker(draw, rng, clean=(mode == "val_clean"), hand=hand)
    P = PH.browser_points(r[0], r[1]) if r is not None else None
    if P is None:
        return None, None
    f = extract_v4(P["xy"], P["t"], P["u"], y_gain=r[1]["yGain"], max_steps=MAX_STEPS, flat=bool(r[1]["invertY"]))
    if f is not None and mode == "train":
        f = apply_spec_augment(np.asarray(f, np.float32), rng)
    return f, None                                        # features_v4 gives no pen-down target


def train_sample(draw, rng):
    f, pen = _features(draw, rng, "train")
    return None if f is None else (f, pen)


def eval_sample(draw, seed, hand="sliding", wild=False):
    f, _ = _features(np.asarray(draw, np.float32), np.random.default_rng(seed), "eval_wild" if wild else "val_clean", hand)
    return None if f is None else np.asarray(f, np.float32)


class Generator:
    """Uses the lightweight memmap loader_v4.Generator (deduplicated BRUSH + PenPal + PluColl real-in-air words!)."""
    def __init__(self, packed):
        import loader_v4
        self.gen = loader_v4.Generator(packed)

    def sample(self, rng):
        return self.gen.sample(rng)
