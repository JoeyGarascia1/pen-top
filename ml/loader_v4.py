"""Training data for train_v4.py: memory-mapped strokes, multi-dataset line generator, bucketed batches, worker processes.

Workers are plain `python loader_v4.py --worker` processes that never import torch (about 70 MB each) and share one
memory-mapped stroke file, so they cost little on an 8 GB Mac. They stream finished batches through a pipe.
Lines are grouped by length into a few fixed widths: less padding, and MPS compiles only one graph per width.

Data mix (v5 data expansion):
  - ~20% Deduplicated BRUSH phrases with count^-0.5 phrase frequency de-biasing
  - <=16% (15%) Expanded PenPal (50k clean lines, capped so 11 train styles never dominate)
  - ~10% PluColl real-in-air multi-word phrases (35 writers, eos=2 real air)
  - ~19% UNIPEN real-in-air lines/sentences + per-writer stitched words (eos=2 real air)
  - ~14% BRUSH per-writer word stitching
  - ~22% Per-writer char stitching (BRUSH pure-lowercase + UJIpenchars2 + UNIPEN + MathWriting
         digits & alphanumeric tokens like 'room 402', '2026', '8 30 am') with true writer H_px kerning
  + Temporal Stitch-CutMix (p=0.22): stitches two shorter lines (8-18 chars each) with H_px-scaled
    inter-word gap to build natural 24-48 char sentences for MAX_STEPS=640 and prevent memorization.

A data plug-in (--data) is a module with class Generator(packed_dir) and sample(rng) -> (draw (N, 3) float32, text) or None.
A simulator plug-in may return None as the pen-down target; those frames are left out of the pen-down loss.
"""
import argparse, importlib, json, os, pickle, queue, subprocess, sys, threading, time
from collections import Counter
from pathlib import Path
import numpy as np

ML = Path(__file__).resolve().parent
PACKED = ML / "data" / "packed"
CHARS = " abcdefghijklmnopqrstuvwxyz0123456789'"          # must equal model.CHARS (train_v4.py checks)
C2I = {c: i + 1 for i, c in enumerate(CHARS)}
WIDTHS = (0.45, 0.65, 0.85, 1.0)                          # batch widths as a share of MAX_STEPS

# Everyday words that pair naturally with numeric/alphanumeric tokens for strong 0-9 digit coverage
NUM_PREFIX_WORDS = (
    "room", "apt", "page", "gate", "flight", "suite", "box", "unit", "floor", "line",
    "code", "item", "order", "part", "level", "track", "seat", "lane", "route", "bus",
    "year", "day", "may", "june", "july", "oct", "nov", "dec", "jan", "feb", "mar", "apr",
)
NUM_SUFFIX_WORDS = (
    "am", "pm", "dollars", "percent", "miles", "days", "hours", "mins", "items", "feet", "kg", "lbs",
)


def encode(text):
    return [C2I[c] for c in " ".join(text.lower().split()) if c in C2I]


def _finite_f16(d):
    a = np.ascontiguousarray(d, np.float16)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < 3 or not np.isfinite(a).all():
        return None
    return a


def prepare():
    """Once: pack all training .pt caches into one atomic memory-mappable stroke file + index."""
    import torch
    sys.path.insert(0, str(ML))
    from model import normalize_target_text

    c = torch.load(ML / "data/v2_dataset.pt", weights_only=False)
    pp = torch.load(ML / "data/penpal_prepared.pt", weights_only=False)
    PACKED.mkdir(parents=True, exist_ok=True)
    off, n = [0], 0
    counts = {}

    tmp_strokes = PACKED / "strokes.f16.tmp"
    tmp_offsets = PACKED / "offsets.npy.tmp"
    tmp_index = PACKED / "index.pkl.tmp"

    with open(tmp_strokes, "wb") as f:
        def add(d):
            nonlocal n
            a = _finite_f16(d)
            if a is None:
                return None
            a.tofile(f)
            n += len(a)
            off.append(n)
            return len(off) - 2

        # 1. BRUSH train phrases (deduplicate exact (writer, text) pairs)
        brush_rows, seen_brush = [], set()
        for wid, t, d in c["train_phrases"]:
            key = (int(wid), t)
            if key in seen_brush:
                continue
            idx = add(d)
            if idx is not None:
                seen_brush.add(key)
                brush_rows.append((t, idx))
        ix = {"brush": brush_rows}
        counts["brush_phrases"] = len(brush_rows)

        # 2. Expanded PenPal train lines (styles 2000..2010 only; val untouched!)
        pp_rows = []
        for _, t, d in pp["train"]:
            idx = add(d)
            if idx is not None:
                pp_rows.append((t, idx))
        ix["penpal"] = pp_rows
        counts["penpal_train"] = len(pp_rows)

        # 3. BRUSH per-writer words, pure-lowercase chars, and separate uppercase chars
        ix["words"] = {}
        for w, rows in c["train_words_by_writer"].items():
            packed_w = [(t, idx) for t, d in rows if (idx := add(d)) is not None]
            if packed_w:
                ix["words"][int(w)] = packed_w
        counts["brush_words"] = sum(len(v) for v in ix["words"].values())

        ix["chars"] = {}
        for w, b in c["train_chars_by_writer"].items():
            pb = {}
            for ch, ds in b.items():
                # Guard: strictly lowercase / digits / apostrophe (Bug #5)
                if len(ch) == 1 and ch.isupper():
                    continue
                ids = [idx for d in ds if (idx := add(d)) is not None]
                if ids:
                    pb[ch] = ids
            if pb:
                ix["chars"][int(w)] = pb
        counts["brush_lower_chars"] = sum(len(v) for b in ix["chars"].values() for v in b.values())

        ix["chars_upper"] = {}
        for w, b in c.get("train_upper_chars_by_writer", {}).items():
            pb = {}
            for ch, ds in b.items():
                ids = [idx for d in ds if (idx := add(d)) is not None]
                if ids:
                    pb[ch] = ids
            if pb:
                ix["chars_upper"][int(w)] = pb
        counts["brush_upper_chars"] = sum(len(v) for b in ix["chars_upper"].values() for v in b.values())

        # 4. PluColl real-in-air words by train writer
        plu_p = ML / "data/plucoll_prepared.pt"
        ix["plucoll"] = {}
        if plu_p.exists():
            plu = torch.load(plu_p, weights_only=False)
            for w, rows in plu["train_by_writer"].items():
                packed_w = [(t, idx) for t, d in rows if (idx := add(d)) is not None]
                if packed_w:
                    ix["plucoll"][w] = packed_w
            del plu
        counts["plucoll_words"] = sum(len(v) for v in ix["plucoll"].values())

        # 5. UNIPEN real-in-air lines, per-writer words, and per-writer chars/digits/upper
        uni_p = ML / "data/unipen_prepared.pt"
        ix["unipen_lines"] = []
        ix["unipen_words"] = {}
        ix["unipen_chars"] = {}
        ix["unipen_digits"] = {}
        ix["unipen_upper"] = {}
        if uni_p.exists():
            uni = torch.load(uni_p, weights_only=False)
            for _, t, d in uni.get("train_lines", []):
                idx = add(d)
                if idx is not None:
                    ix["unipen_lines"].append((t, idx))
            for w, rows in uni.get("train_words_by_writer", {}).items():
                packed_w = [(t, idx) for t, d in rows if (idx := add(d)) is not None]
                if len(packed_w) >= 8:
                    ix["unipen_words"][w] = packed_w
            for w, b in uni.get("train_chars_by_writer", {}).items():
                pb = {ch: ids for ch, ds in b.items() if (ids := [i for d in ds if (i := add(d)) is not None])}
                if len(pb) >= 18:
                    ix["unipen_chars"][w] = pb
            for w, b in uni.get("train_digits_by_writer", {}).items():
                pb = {ch: ids for ch, ds in b.items() if (ids := [i for d in ds if (i := add(d)) is not None])}
                if pb:
                    ix["unipen_digits"][w] = pb
            for w, b in uni.get("train_upper_by_writer", {}).items():
                pb = {ch: ids for ch, ds in b.items() if (ids := [i for d in ds if (i := add(d)) is not None])}
                if pb:
                    ix["unipen_upper"][w] = pb
            del uni
        counts["unipen_lines"] = len(ix["unipen_lines"])
        counts["unipen_words"] = sum(len(v) for v in ix["unipen_words"].values())
        counts["unipen_char_writers"] = len(ix["unipen_chars"])

        # 6. UJIpenchars2 (writers 1..40 train only; 41..60 reserved for val)
        uji_p = ML / "data/ujipenchars2_prepared.pt"
        ix["uji_lower"] = {}
        ix["uji_upper"] = {}
        ix["uji_digits"] = {}
        if uji_p.exists():
            uji = torch.load(uji_p, weights_only=False)
            for src_k, dst_k in (("train_lower", "uji_lower"), ("train_upper", "uji_upper"), ("train_digits", "uji_digits")):
                for w, b in uji.get(src_k, {}).items():
                    pb = {ch: ids for ch, ds in b.items() if (ids := [i for d in ds if (i := add(d)) is not None])}
                    if pb:
                        ix[dst_k][int(w)] = pb
            del uji
        counts["uji_writers"] = len(ix["uji_lower"])
        counts["uji_chars"] = (
            sum(len(v) for b in ix["uji_lower"].values() for v in b.values())
            + sum(len(v) for b in ix["uji_upper"].values() for v in b.values())
            + sum(len(v) for b in ix["uji_digits"].values() for v in b.values())
        )

        # 7. MathWriting isolated human digits & letters (train splits only!)
        mw_p = ML / "data/mathwriting_prepared.pt"
        ix["mw_digits"] = {}
        ix["mw_lower"] = {}
        ix["mw_upper"] = {}
        if mw_p.exists():
            mw = torch.load(mw_p, weights_only=False)
            for src_k, dst_k in (("train_digits", "mw_digits"), ("train_lower", "mw_lower"), ("train_upper", "mw_upper")):
                for ch, ds in mw.get(src_k, {}).items():
                    ids = [i for d in ds if (i := add(d)) is not None]
                    if ids:
                        ix[dst_k][ch] = ids
            del mw
        counts["mw_digits"] = sum(len(v) for v in ix["mw_digits"].values())
        counts["mw_lower"] = sum(len(v) for v in ix["mw_lower"].values())
        counts["mw_upper"] = sum(len(v) for v in ix["mw_upper"].values())

    ix["common"] = c["common_words"]
    p = ML / "data/english_sentences.txt"
    lines = p.read_text(errors="ignore").splitlines() if p.exists() else []
    ix["sentences"] = [s for s in map(normalize_target_text, lines) if len(s) >= 6]
    del c, pp

    import evalkit                                         # dev split only (writers 150-159 + penpal val style 0)
    ix["dev"] = {k: [(t, np.asarray(d, np.float16)) for _, t, d in v] for k, v in evalkit.load_sets("dev").items()}

    with open(tmp_index, "wb") as fh:
        pickle.dump(ix, fh, protocol=pickle.HIGHEST_PROTOCOL)
    with open(tmp_offsets, "wb") as fh:
        np.save(fh, np.array(off, np.int64))

    os.replace(tmp_strokes, PACKED / "strokes.f16")
    os.replace(tmp_offsets, PACKED / "offsets.npy")
    os.replace(tmp_index, PACKED / "index.pkl")

    mb_s = (PACKED / "strokes.f16").stat().st_size / (1024 * 1024)
    mb_i = (PACKED / "index.pkl").stat().st_size / (1024 * 1024)
    print(f"packed {len(off) - 1:,} drawings, {n:,} points ({mb_s:.1f} MB strokes + {mb_i:.1f} MB index)")
    print("dataset counts:", json.dumps(counts, indent=2))


class Generator:
    """Multi-dataset handwriting line generator with de-biased BRUSH, H_px-scaled kerning, and Temporal Stitch-CutMix."""

    def __init__(self, packed=PACKED):
        ix = pickle.load(open(packed / "index.pkl", "rb"))
        self.off = np.load(packed / "offsets.npy")
        self.pts = np.memmap(packed / "strokes.f16", np.float16, "r").reshape(-1, 3)

        self.brush = ix["brush"]
        self.penpal = ix["penpal"]
        self.common = ix["common"]
        self.sentences = ix["sentences"]

        # Phrase frequency de-biasing (count^-0.5) for BRUSH phrases
        if self.brush:
            cnt = Counter(t for t, _ in self.brush)
            w = np.array([cnt[t] ** -0.5 for t, _ in self.brush], dtype=np.float64)
            w /= w.sum()
            self.brush_cdf = np.cumsum(w)
            self.brush_cdf[-1] = 1.0
        else:
            self.brush_cdf = None

        self.words = [v for v in ix["words"].values() if len(v) >= 20]
        self.plucoll = [v for v in ix.get("plucoll", {}).values() if len(v) >= 20]

        # UNIPEN lines (with mild frequency de-biasing too) & per-writer words
        self.unipen_lines = ix.get("unipen_lines", [])
        if self.unipen_lines:
            ucnt = Counter(t for t, _ in self.unipen_lines)
            uw = np.array([ucnt[t] ** -0.5 for t, _ in self.unipen_lines], dtype=np.float64)
            uw /= uw.sum()
            self.unipen_lines_cdf = np.cumsum(uw)
            self.unipen_lines_cdf[-1] = 1.0
        else:
            self.unipen_lines_cdf = None
        self.unipen_words = [v for v in ix.get("unipen_words", {}).values() if len(v) >= 12]

        # Per-writer character banks with precomputed true median (H_px, y_base)
        # Each entry: dict(lower=..., upper=..., digits=..., h_px=float, y_base=float)
        self.brush_char_banks = []
        brush_up_map = ix.get("chars_upper", {})
        for wid, b in ix["chars"].items():
            low = {ch: ids for ch, ids in b.items() if ch.islower() or ch == "'"}
            dig = {ch: ids for ch, ids in b.items() if ch.isdigit()}
            if len(low) >= 22:
                h_px, y_base = self._writer_metrics(low)
                self.brush_char_banks.append(
                    dict(lower=low, upper=brush_up_map.get(wid, {}), digits=dig, h_px=h_px, y_base=y_base)
                )

        self.uji_char_banks = []
        uji_up_map = ix.get("uji_upper", {})
        uji_dg_map = ix.get("uji_digits", {})
        for wid, b in ix.get("uji_lower", {}).items():
            if len(b) >= 22:
                h_px, y_base = self._writer_metrics(b)
                self.uji_char_banks.append(
                    dict(lower=b, upper=uji_up_map.get(wid, {}), digits=uji_dg_map.get(wid, {}), h_px=h_px, y_base=y_base)
                )

        self.unipen_char_banks = []
        uni_up_map = ix.get("unipen_upper", {})
        uni_dg_map = ix.get("unipen_digits", {})
        for wid, b in ix.get("unipen_chars", {}).items():
            if len(b) >= 20:
                h_px, y_base = self._writer_metrics(b)
                self.unipen_char_banks.append(
                    dict(lower=b, upper=uni_up_map.get(wid, {}), digits=uni_dg_map.get(wid, {}), h_px=h_px, y_base=y_base)
                )

        self.mw_digits = ix.get("mw_digits", {})
        self.mw_lower = ix.get("mw_lower", {})
        self.mw_upper = ix.get("mw_upper", {})
        self.mw_bank = None
        if len(self.mw_lower) >= 24 and len(self.mw_digits) == 10:
            self.mw_bank = dict(lower=self.mw_lower, upper=self.mw_upper, digits=self.mw_digits, h_px=52.0, y_base=100.0)

        # Build normalized source mix weights:
        # BRUSH 20% | PenPal 15% (<=16%) | PluColl 10% | UNIPEN 19% | BRUSH-words 14% | Char-stitch 22%
        raw_mix = [
            ("brush", 0.20 if self.brush else 0.0),
            ("penpal", 0.15 if self.penpal else 0.0),
            ("plucoll", 0.10 if self.plucoll else 0.0),
            ("unipen", 0.19 if (self.unipen_lines or self.unipen_words) else 0.0),
            ("brush_words", 0.14 if self.words else 0.0),
            ("chars", 0.22 if (self.brush_char_banks or self.uji_char_banks or self.unipen_char_banks) else 0.0),
        ]
        tot_w = sum(w for _, w in raw_mix)
        self.source_names = [k for k, w in raw_mix if w > 0]
        probs = np.array([w / tot_w for _, w in raw_mix if w > 0], dtype=np.float64)
        self.source_cdf = np.cumsum(probs)
        self.source_cdf[-1] = 1.0

    def draw(self, i):
        return np.array(self.pts[self.off[i]:self.off[i + 1]], np.float32)

    @staticmethod
    def pick(rng, seq):
        return seq[int(rng.integers(len(seq)))]

    def _writer_metrics(self, lower_bank):
        """Measure true median letter height H_px and baseline y_base for one writer."""
        hs, bases = [], []
        for ch, idxs in lower_bank.items():
            if not ch.islower():
                continue
            for idx in idxs[:4]:
                a = self.draw(idx)
                dn = a[:, 2] < 1.5
                ys = a[dn, 1] if int(dn.sum()) >= 3 else a[:, 1]
                h = float(ys.max() - ys.min())
                if h >= 4.0:
                    hs.append(h)
                if ch in "acemnorsuvwxz":
                    bases.append(float(np.percentile(ys, 92)))
        h_px = float(np.clip(np.median(hs) if hs else 28.0, 12.0, 120.0))
        y_base = float(np.median(bases)) if bases else 97.0
        return h_px, y_base

    def _stitch_words_from_bank(self, bank, rng, max_chars=36, max_words=5):
        out, texts, x, tot = [], [], 0.0, 0
        for _ in range(int(rng.integers(2, max_words + 1))):
            w, i = self.pick(rng, bank)
            if tot + len(w) + 1 > max_chars:
                break
            a = self.draw(i)
            dn = a[:, 2] < 1.5
            if int(dn.sum()) < 4:
                continue
            a[:, 0] -= float(a[dn, 0].min())
            a[-1, 2] = 1.0
            h = max(16.0, float(np.subtract(*np.percentile(a[dn, 1], [90, 10]))))
            if out:
                x += h * rng.uniform(0.55, 1.10)
                a[:, 1] += rng.uniform(-0.07, 0.07) * h
            a[:, 0] += x
            x = float(a[dn, 0].max())
            out.append(a)
            texts.append(w)
            tot += len(w) + 1
        return (np.concatenate(out), " ".join(texts)) if out else None

    def _make_numeric_phrase(self, rng):
        """Generate natural numeric/alphanumeric tokens ('room 402', '2026', '8 30 am', 'b12')."""
        kind = int(rng.integers(6))
        if kind == 0:
            # 'room 402', 'page 17', 'gate 29'
            pfx = NUM_PREFIX_WORDS[int(rng.integers(len(NUM_PREFIX_WORDS)))]
            num = str(int(rng.integers(1, 999)))
            return [pfx, num]
        if kind == 1:
            # Time: '8 30 am', '11 45 pm'
            hr = str(int(rng.integers(1, 13)))
            mn = f"{int(rng.integers(0, 60)):02d}"
            sfx = "am" if rng.random() < 0.5 else "pm"
            return [hr, mn, sfx]
        if kind == 2:
            # Year or count + unit: '2026', '45 dollars', '14 days'
            if rng.random() < 0.45:
                return [str(int(rng.integers(1970, 2032)))]
            num = str(int(rng.integers(2, 500)))
            sfx = NUM_SUFFIX_WORDS[int(rng.integers(len(NUM_SUFFIX_WORDS)))]
            return [num, sfx]
        if kind == 3:
            # Alphanumeric code: 'b12', 'a4', 'v5', '3d', 'x90'
            let = "abcdefghkmnpqrstuvwxyz"[int(rng.integers(22))]
            num = str(int(rng.integers(1, 99)))
            return [f"{let}{num}" if rng.random() < 0.7 else f"{num}{let}"]
        if kind == 4:
            # Multi-group numbers (zip/phone/date): '555 0192', '12 25 2026'
            if rng.random() < 0.5:
                return [f"{int(rng.integers(100, 999))}", f"{int(rng.integers(1000, 9999))}"]
            return [str(int(rng.integers(1, 13))), str(int(rng.integers(1, 29))), str(int(rng.integers(2015, 2030)))]
        # Pure digits sequence
        n_digs = int(rng.integers(2, 6))
        return ["".join(str(int(rng.integers(0, 10))) for _ in range(n_digs))]

    def _pick_char_bank(self, rng):
        """Select a writer char bank across BRUSH (~54%), UJIpenchars2 (~26%), UNIPEN (~12%), MathWriting (~8%)."""
        pools = []
        if self.brush_char_banks:
            pools.append((self.brush_char_banks, 0.54, False))
        if self.uji_char_banks:
            pools.append((self.uji_char_banks, 0.26, False))
        if self.unipen_char_banks:
            pools.append((self.unipen_char_banks, 0.12, False))
        if self.mw_bank is not None:
            pools.append(([self.mw_bank], 0.08, True))
        tot = sum(w for _, w, _ in pools)
        r = rng.random() * tot
        acc = 0.0
        for seq, w, is_mw in pools:
            acc += w
            if r <= acc:
                return self.pick(rng, seq), is_mw
        return self.pick(rng, pools[0][0]), pools[0][2]

    def _sample_char_stitched(self, rng):
        bank, is_mw = self._pick_char_bank(rng)
        lower, upper, digits = bank["lower"], bank["upper"], bank["digits"]
        h_px, y_base = bank["h_px"], bank["y_base"]

        # Choose everyday sentence words + inject alphanumeric/digit tokens (~38% of char-stitched lines!)
        r_mode = rng.random()
        if is_mw or r_mode < 0.16:
            # Pure numeric / alphanumeric / short mixed tokens
            words = self._make_numeric_phrase(rng)
            if rng.random() < 0.55:
                words = words + [self.common[int(rng.integers(2500))]]
        else:
            if self.sentences and rng.random() < 0.62:
                tok = self.pick(rng, self.sentences).split()
                s = int(rng.integers(len(tok)))
                words = list(tok[s:s + int(rng.integers(3, 6))])
            else:
                words = [
                    self.common[int(rng.integers(2500 if rng.random() < 0.7 else len(self.common)))]
                    for _ in range(int(rng.integers(2, 5)))
                ]
            # Inject a natural digit/alphanum token into ~32% of English char-stitched lines!
            if rng.random() < 0.32:
                num_toks = self._make_numeric_phrase(rng)
                pos = int(rng.integers(0, len(words) + 1))
                words = words[:pos] + num_toks + words[pos:]

        out, texts, x, tot = [], [], 0.0, 0
        for wi, w in enumerate(words):
            if not w or tot + len(w) + 1 > 34:
                break
            # Check every character in w can be drawn cleanly
            ok = True
            for ch in w:
                if ch.isdigit():
                    if ch not in digits and ch not in self.mw_digits:
                        ok = False
                        break
                elif ch not in lower:
                    ok = False
                    break
            if not ok:
                continue

            if out:
                x += h_px * rng.uniform(0.55, 1.10)

            for ci, ch in enumerate(w):
                a = None
                if ch.isdigit():
                    use_mw = (ch not in digits) or (ch in self.mw_digits and rng.random() < 0.45)
                    if use_mw:
                        a = self.draw(self.pick(rng, self.mw_digits[ch]))
                        # Scale MathWriting digit (height=65 px on baseline=100) cleanly to writer's H_px & y_base!
                        mw_scale = (h_px * 1.22) / 65.0
                        a[:, 0] *= mw_scale
                        a[:, 1] = (a[:, 1] - 100.0) * mw_scale + y_base
                    else:
                        a = self.draw(self.pick(rng, digits[ch]))
                else:
                    # Strictly pure lowercase mid-word; occasional natural word-initial capital only at ci == 0!
                    up_ch = ch.upper()
                    cap_p = 0.16 if (wi == 0 and ci == 0) else (0.04 if ci == 0 else 0.0)
                    if cap_p > 0.0 and up_ch in upper and rng.random() < cap_p:
                        a = self.draw(self.pick(rng, upper[up_ch]))
                    else:
                        a = self.draw(self.pick(rng, lower[ch]))

                dn = a[:, 2] < 1.5
                if int(dn.sum()) < 2:
                    continue
                a[:, 0] -= float(a[dn, 0].min())
                a[-1, 2] = 1.0
                if ci > 0:
                    x += h_px * rng.uniform(0.05, 0.22)
                a[:, 0] += x
                a[:, 1] += h_px * rng.uniform(-0.07, 0.07)
                x = float(a[dn, 0].max())
                out.append(a)

            texts.append(w)
            tot += len(w) + 1

        return (np.concatenate(out), " ".join(texts)) if out else None

    def _sample_one(self, rng):
        src = self.source_names[int(np.searchsorted(self.source_cdf, rng.random()))]
        if src == "brush":
            idx = int(np.searchsorted(self.brush_cdf, rng.random()))
            text, i = self.brush[idx]
            return self.draw(i), text
        if src == "penpal":
            text, i = self.pick(rng, self.penpal)
            return self.draw(i), text
        if src == "plucoll":
            return self._stitch_words_from_bank(self.pick(rng, self.plucoll), rng, max_chars=34, max_words=4)
        if src == "unipen":
            use_lines = bool(self.unipen_lines) and (not self.unipen_words or rng.random() < 0.55)
            if use_lines:
                idx = int(np.searchsorted(self.unipen_lines_cdf, rng.random()))
                text, i = self.unipen_lines[idx]
                return self.draw(i), text
            return self._stitch_words_from_bank(self.pick(rng, self.unipen_words), rng, max_chars=34, max_words=4)
        if src == "brush_words":
            return self._stitch_words_from_bank(self.pick(rng, self.words), rng, max_chars=34, max_words=4)
        return self._sample_char_stitched(rng)

    @staticmethod
    def _stitch_two_lines(d1, t1, d2, t2, rng):
        """Temporal Stitch-CutMix: normalize d2 to d1's H_px & baseline and concatenate with H_px-scaled space."""
        dn1 = d1[:, 2] < 1.5
        dn2 = d2[:, 2] < 1.5
        if int(dn1.sum()) < 6 or int(dn2.sum()) < 6:
            return d1, t1
        h1 = float(np.subtract(*np.percentile(d1[dn1, 1], [90, 10])))
        h2 = float(np.subtract(*np.percentile(d2[dn2, 1], [90, 10])))
        if h1 < 4.0 or h2 < 4.0:
            return d1, t1

        scale = float(np.clip(h1 / h2, 0.35, 3.0))
        a1 = d1.copy()
        a1[-1, 2] = 1.0
        y1_med = float(np.median(a1[dn1, 1]))
        x1_max = float(a1[dn1, 0].max())

        a2 = d2.copy()
        x2_min = float(a2[dn2, 0].min())
        y2_med = float(np.median(a2[dn2, 1]))
        a2[:, 0] = (a2[:, 0] - x2_min) * scale + x1_max + h1 * rng.uniform(0.55, 1.10)
        a2[:, 1] = (a2[:, 1] - y2_med) * scale + y1_med + h1 * rng.uniform(-0.08, 0.08)
        a2[-1, 2] = 1.0
        return np.concatenate([a1, a2], axis=0), f"{t1} {t2}"

    def sample(self, rng):
        s1 = self._sample_one(rng)
        if s1 is None:
            return None
        d1, t1 = s1
        # Temporal Stitch-CutMix (p=0.22): join two shorter lines (8-22 chars) into natural 20-48 char sentences!
        if 8 <= len(t1) <= 22 and rng.random() < 0.22:
            for _ in range(4):
                s2 = self._sample_one(rng)
                if s2 is None:
                    continue
                d2, t2 = s2
                if 6 <= len(t2) <= 22 and len(t1) + 1 + len(t2) <= 48:
                    return self._stitch_two_lines(d1, t1, d2, t2, rng)
        return d1, t1


def widths(max_steps):
    return [int(np.ceil(max_steps * w / 16) * 16) for w in WIDTHS]


def batches(sim, gen, seed, frames, min_batch=4):
    """Endless stream of (features, lengths, pen_down at half rate, targets, target_lengths)."""
    rng = np.random.default_rng(seed)
    W = widths(sim.MAX_STEPS)
    mb = max(1, int(min_batch))
    size = {w: max(mb, frames // w // 2 * 2) for w in W}
    wait = {w: [] for w in W}
    while True:
        s = gen.sample(rng)
        if s is None:
            continue
        ids = encode(s[1])
        r = sim.train_sample(s[0], rng) if ids else None
        if r is None or len(r[0]) < 12 or (len(r[0]) + 1) // 2 <= len(ids) + 1 or not np.isfinite(r[0]).all():
            continue
        w = next((w for w in W if w >= len(r[0])), W[-1])
        q = wait[w]
        q.append((r[0][:w], np.full(1, -1) if r[1] is None else r[1][:w], ids))
        if len(q) == size[w]:
            x = np.zeros((len(q), w, sim.IN_FEATURES), np.float32)
            pen = np.full((len(q), w), -1, np.float32)      # -1 = no target
            for i, (f, p, _) in enumerate(q):
                x[i, :len(f)] = f
                pen[i, :len(p)] = p
            yield (x, np.array([len(f) for f, _, _ in q]), pen[:, ::2],
                   np.concatenate([np.array(t) for _, _, t in q]), np.array([len(t) for _, _, t in q]))
            wait[w] = []


class Stream:
    """Reads worker processes in turn, so the order does not depend on timing."""

    def __init__(self, sim, data, seed, frames, workers, min_batch=4):
        self.procs = [subprocess.Popen([sys.executable, str(ML / "loader_v4.py"), "--worker", "--sim", sim, "--data", data,
                                        "--seed", str(seed * 1000 + k), "--frames", str(frames),
                                        "--min-batch", str(max(1, int(min_batch)))], stdout=subprocess.PIPE,
                                       env={**os.environ, "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"})
                      for k in range(workers)]
        self.qs = [queue.Queue(maxsize=6) for _ in self.procs]
        for p, q in zip(self.procs, self.qs):
            threading.Thread(target=self._read, args=(p, q), daemon=True).start()
        self.k = 0

    @staticmethod
    def _read(p, q):
        try:
            while True:
                q.put(pickle.load(p.stdout))
        except Exception as e:                     # EOF or a crashed worker
            q.put(e)

    def next(self):
        b = self.qs[self.k % len(self.qs)].get()
        self.k += 1
        if isinstance(b, Exception):
            raise RuntimeError("a data worker stopped, see its error above") from b
        return b

    def close(self):
        for p in self.procs:
            p.terminate()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--worker", action="store_true")
    a.add_argument("--prepare", action="store_true")
    a.add_argument("--sim", default="sim_stereo")
    a.add_argument("--data", default="loader_v4")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--frames", type=int, default=13824)
    a.add_argument("--min-batch", type=int, default=4)
    a = a.parse_args()
    sys.path.insert(0, str(ML))
    if a.prepare:
        prepare()
        sys.exit()
    sim, gen = importlib.import_module(a.sim), importlib.import_module(a.data).Generator(PACKED)
    stream = batches(sim, gen, a.seed, a.frames, a.min_batch)
    if a.worker:
        out = sys.stdout.buffer
        try:
            for b in stream:
                pickle.dump(b, out, protocol=5)
                out.flush()
        except BrokenPipeError:
            pass
    else:                                          # speed and shape check
        t, n, fill, n_bad = time.time(), 0, [], 0
        while time.time() - t < 8:
            b = next(stream)
            if not np.isfinite(b[0]).all():
                n_bad += 1
            n += len(b[1])
            fill.append(b[1].sum() / b[0].shape[0] / b[0].shape[1])
        print(
            f"{n / (time.time() - t):.0f} lines/s in one process ({a.sim}), "
            f"filled share {np.mean(fill):.2f}, widths {widths(sim.MAX_STEPS)}, non_finite_batches={n_bad}"
        )
