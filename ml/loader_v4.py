"""Training data for train_v4.py: memory-mapped strokes, line generator, bucketed batches, worker processes.

Workers are plain `python loader_v4.py --worker` processes that never import torch (about 60 MB each) and share one
memory-mapped stroke file, so they cost little on an 8 GB Mac. They stream finished batches through a pipe.
Lines are grouped by length into a few fixed widths: less padding, and MPS compiles only one graph per width.

A data plug-in (--data) is a module with class Generator(packed_dir) and sample(rng) -> (draw (N, 3) float32, text) or None.
A simulator plug-in may return None as the pen-down target; those frames are left out of the pen-down loss.
"""
import argparse, importlib, json, os, pickle, queue, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

ML = Path(__file__).resolve().parent
PACKED = ML / "data" / "packed"
CHARS = " abcdefghijklmnopqrstuvwxyz0123456789'"          # must equal model.CHARS (train_v4.py checks)
C2I = {c: i + 1 for i, c in enumerate(CHARS)}
WIDTHS = (0.45, 0.65, 0.85, 1.0)                          # batch widths as a share of MAX_STEPS


def encode(text):
    return [C2I[c] for c in " ".join(text.lower().split()) if c in C2I]


def prepare():
    """Once: turn the .pt caches into one memory-mappable stroke file plus an index. Needs torch, about 1.5 GB RAM."""
    import torch
    sys.path.insert(0, str(ML))
    from model import normalize_target_text
    c = torch.load(ML / "data/v2_dataset.pt", weights_only=False)
    pp = torch.load(ML / "data/penpal_prepared.pt", weights_only=False)
    PACKED.mkdir(parents=True, exist_ok=True)
    off, n = [0], 0
    with open(PACKED / "strokes.f16.tmp", "wb") as f:
        def add(d):
            nonlocal n
            np.ascontiguousarray(d, np.float16).tofile(f)
            n += len(d); off.append(n)
            return len(off) - 2
        ix = {k: [(t, add(d)) for _, t, d in rows] for k, rows in (("brush", c["train_phrases"]), ("penpal", pp["train"]))}
        ix["words"] = {int(w): [(t, add(d)) for t, d in rows] for w, rows in c["train_words_by_writer"].items()}
        ix["chars"] = {int(w): {ch: [add(d) for d in ds] for ch, ds in b.items()} for w, b in c["train_chars_by_writer"].items()}
        plu_p = ML / "data/plucoll_prepared.pt"
        if plu_p.exists():
            plu = torch.load(plu_p, weights_only=False)
            ix["plucoll"] = {w: [(t, add(d)) for t, d in rows] for w, rows in plu["train_by_writer"].items()}
            del plu
        else:
            ix["plucoll"] = {}
    ix["common"] = c["common_words"]
    p = ML / "data/english_sentences.txt"
    lines = p.read_text(errors="ignore").splitlines() if p.exists() else []
    ix["sentences"] = [s for s in map(normalize_target_text, lines) if len(s) >= 6]
    del c, pp
    import evalkit                                         # dev split only
    ix["dev"] = {k: [(t, np.asarray(d, np.float16)) for _, t, d in v] for k, v in evalkit.load_sets("dev").items()}
    pickle.dump(ix, open(PACKED / "index.pkl", "wb"))
    np.save(PACKED / "offsets.npy", np.array(off, np.int64))
    os.replace(PACKED / "strokes.f16.tmp", PACKED / "strokes.f16")
    print("packed", len(off) - 1, "drawings,", n, "points")


class Generator:
    """Same four sources and proportions as train_v3.py. The training mix itself is not changed here."""

    def __init__(self, packed=PACKED):
        ix = pickle.load(open(packed / "index.pkl", "rb"))
        self.off = np.load(packed / "offsets.npy")
        self.pts = np.memmap(packed / "strokes.f16", np.float16, "r").reshape(-1, 3)
        self.brush, self.penpal, self.common, self.sentences = ix["brush"], ix["penpal"], ix["common"], ix["sentences"]
        self.words = [v for v in ix["words"].values() if len(v) >= 20]
        self.chars = [b for b in ix["chars"].values() if len(b) >= 24]
        self.plucoll = [v for v in ix.get("plucoll", {}).values() if len(v) >= 20]

    def draw(self, i):
        return np.array(self.pts[self.off[i]:self.off[i + 1]], np.float32)

    @staticmethod
    def pick(rng, seq):
        return seq[int(rng.integers(len(seq)))]

    def sample(self, rng):
        r = rng.random()
        # 12% PluColl real-in-air multi-word phrases (35 additional writers with real Z=0 pen-up trajectories!)
        if self.plucoll and r < 0.12:
            bank, out, texts, x, tot = self.pick(rng, self.plucoll), [], [], 0.0, 0
            for _ in range(int(rng.integers(2, 5))):
                w, i = self.pick(rng, bank)
                if tot + len(w) + 1 > 34:
                    break
                a = self.draw(i)
                dn = a[:, 2] < 1.5
                if dn.sum() < 4:
                    continue
                a[:, 0] -= float(a[dn, 0].min()); a[-1, 2] = 1.0
                h = max(18.0, float(np.subtract(*np.percentile(a[dn, 1], [90, 10]))))
                if out:
                    x += h * rng.uniform(0.60, 1.25); a[:, 1] += rng.uniform(-0.07, 0.07) * h
                a[:, 0] += x; x = float(a[dn, 0].max())
                out.append(a); texts.append(w); tot += len(w) + 1
            return (np.concatenate(out), " ".join(texts)) if out else None
        if r < 0.60:
            text, i = self.pick(rng, self.brush if r < 0.36 else self.penpal)
            return self.draw(i), text
        if r < 0.82:
            bank, out, texts, x, tot = self.pick(rng, self.words), [], [], 0.0, 0
            for _ in range(int(rng.integers(2, 5))):
                w, i = self.pick(rng, bank)
                if tot + len(w) + 1 > 34:
                    break
                a = self.draw(i); a[:, 0] -= a[:, 0].min(); a[-1, 2] = 1.0
                h = max(20.0, float(np.subtract(*np.percentile(a[:, 1], [90, 10]))))
                if out:
                    x += h * rng.uniform(0.55, 1.15); a[:, 1] += rng.uniform(-0.07, 0.07) * h
                a[:, 0] += x; x = float(a[:, 0].max())
                out.append(a); texts.append(w); tot += len(w) + 1
            return (np.concatenate(out), " ".join(texts)) if out else None
        bank, words = self.pick(rng, self.chars), []
        if self.sentences and rng.random() < 0.65:
            tok = self.pick(rng, self.sentences).split()
            s = int(rng.integers(len(tok)))
            words = tok[s:s + 5]
        else:
            words = [self.common[int(rng.integers(2500 if rng.random() < 0.7 else len(self.common)))] for _ in range(int(rng.integers(2, 5)))]
        out, texts, x, tot = [], [], 0.0, 0
        for w in words:
            if tot + len(w) + 1 > 30:
                break
            tot += len(w) + 1
            if any(ch not in bank for ch in w):
                continue
            if out:
                x += rng.uniform(34.0, 68.0)
            for ci, ch in enumerate(w):
                a = self.draw(self.pick(rng, bank[ch])); a[:, 0] -= a[:, 0].min(); a[-1, 2] = 1.0
                x += rng.uniform(2.5, 11.0) if ci else 0.0
                a[:, 0] += x; a[:, 1] += rng.uniform(-3.0, 3.0); x = float(a[:, 0].max())
                out.append(a)
            texts.append(w)
        return (np.concatenate(out), " ".join(texts)) if out else None


def widths(max_steps):
    return [int(np.ceil(max_steps * w / 16) * 16) for w in WIDTHS]


def batches(sim, gen, seed, frames):
    """Endless stream of (features, lengths, pen_down at half rate, targets, target_lengths)."""
    rng = np.random.default_rng(seed)
    W = widths(sim.MAX_STEPS)
    size = {w: max(8, frames // w // 4 * 4) for w in W}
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
        q = wait[w]; q.append((r[0][:w], np.full(1, -1) if r[1] is None else r[1][:w], ids))
        if len(q) == size[w]:
            x = np.zeros((len(q), w, sim.IN_FEATURES), np.float32); pen = np.full((len(q), w), -1, np.float32)      # -1 = no target
            for i, (f, p, _) in enumerate(q):
                x[i, :len(f)] = f; pen[i, :len(p)] = p
            yield (x, np.array([len(f) for f, _, _ in q]), pen[:, ::2],
                   np.concatenate([np.array(t) for _, _, t in q]), np.array([len(t) for _, _, t in q]))
            wait[w] = []


class Stream:
    """Reads worker processes in turn, so the order does not depend on timing."""

    def __init__(self, sim, data, seed, frames, workers):
        self.procs = [subprocess.Popen([sys.executable, str(ML / "loader_v4.py"), "--worker", "--sim", sim, "--data", data,
                                        "--seed", str(seed * 1000 + k), "--frames", str(frames)], stdout=subprocess.PIPE,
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
        b = self.qs[self.k % len(self.qs)].get(); self.k += 1
        if isinstance(b, Exception):
            raise RuntimeError("a data worker stopped, see its error above") from b
        return b

    def close(self):
        for p in self.procs:
            p.terminate()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--worker", action="store_true"); a.add_argument("--prepare", action="store_true")
    a.add_argument("--sim", default="sim_live"); a.add_argument("--data", default="loader_v4")
    a.add_argument("--seed", type=int, default=0); a.add_argument("--frames", type=int, default=13824)
    a = a.parse_args()
    sys.path.insert(0, str(ML))
    if a.prepare:
        prepare(); sys.exit()
    sim, gen = importlib.import_module(a.sim), importlib.import_module(a.data).Generator(PACKED)
    stream = batches(sim, gen, a.seed, a.frames)
    if a.worker:
        out = sys.stdout.buffer
        try:
            for b in stream:
                pickle.dump(b, out, protocol=5); out.flush()
        except BrokenPipeError:
            pass
    else:                                          # speed and shape check
        t, n, fill = time.time(), 0, []
        while time.time() - t < 8:
            b = next(stream); n += len(b[1]); fill.append(b[1].sum() / b[0].shape[0] / b[0].shape[1])
        print(f"{n / (time.time() - t):.0f} lines/s in one process, filled share {np.mean(fill):.2f}, widths {widths(sim.MAX_STEPS)}")
