#!/usr/bin/env python3
"""
Checks that ml/beam_search.py and js/neural-worker.js give identical text on the same log-probabilities
under BOTH default (mono) options AND the stereo decoder profile (with entropyGateMin < 1.0) from
models/pentop-v4-stereo-meta.json.

  python3 ml/test_decoder_parity.py                           # runs on live CPU ONNX stereo dev samples
  python3 ml/test_decoder_parity.py runs/lp/*.bin [--max-per-set 90]

Runs of four consecutive readings are also treated as a two-line passage read with two levers,
to test read_passage(). Needs node.
"""
import argparse, json, struct, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
from beam_search import WordLexicon, beam_nbest, read_passage  # noqa: E402

JS = r"""
import fs from 'node:fs'; import path from 'node:path'; import { pathToFileURL } from 'node:url';
const [root, bin, profilesJson] = process.argv.slice(-3);
const profiles = JSON.parse(profilesJson);
globalThis.self = { addEventListener() {} };
globalThis.fetch = async (u) => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(root + u)) });
const mod = path.join(path.dirname(bin), 'worker.mjs'); // the real worker file, plus exports
const workerSrc = fs.readFileSync(root + '/js/neural-worker.js', 'utf8')
  .replace(/from '\.\/([^']+)'/g, (_, f) => `from '${pathToFileURL(path.join(root, 'js', f)).href}'`);
fs.writeFileSync(mod, workerSrc +
  '\nexport { beamNBest, readPassage, ensureLexiconLoaded }; export const lm = () => languageModel; export const setVocab = (v) => (vocab = v);');
const api = await import(pathToFileURL(mod)), b = fs.readFileSync(bin), n = b.readUInt32LE(0), T = JSON.parse(b.subarray(4, 4 + n));
const f = new Float32Array(b.buffer.slice(b.byteOffset + 4 + n)); let off = 0;
const t0 = performance.now(); await api.ensureLexiconLoaded(); const loadMs = performance.now() - t0, lm = api.lm();
api.setVocab(JSON.parse(fs.readFileSync(root + '/models/pentop-v4-stereo-meta.json')).vocab);
const R = T.map((t) => { const r = { lpData: f.subarray(off, off + t * 39), T: t, C: 39 }; off += t * 39; return r; });
const q = (a, p) => +a.sort((x, y) => x - y)[Math.floor(a.length * p)].toFixed(1);
const results = {};
for (const [name, prof] of Object.entries(profiles)) {
  const ms = [], cms = [];
  const single = R.map((r) => {
    const s = performance.now();
    const x = api.beamNBest(r.lpData, r.T, 39, lm, prof)[0];
    ms.push(performance.now() - s);
    return [x.text, x.score];
  });
  const pairs = [];
  for (let i = 0; i + 3 < R.length; i += 4) {
    const s = performance.now();
    pairs.push(api.readPassage([[R[i], R[i + 1]], [R[i + 2], R[i + 3]]], lm, { ...prof, leverSharpness: 1 }).texts.join('/'));
    cms.push(performance.now() - s);
  }
  results[name] = { single, pairs, ms: [q(ms, .5), q(ms, .95), q(ms, .999)], cms: cms.length ? [q(cms, .5), q(cms, .95), q(cms, .999)] : [] };
}
console.log(JSON.stringify({ loadMs: Math.round(loadMs), results }));
"""


def read_bin(fn):
    b = Path(fn).read_bytes()
    n = struct.unpack("<I", b[:4])[0]
    data = np.frombuffer(b, "<f4", offset=4 + n)
    return [(s, data[off:off + T * 39].reshape(T, 39)) for s, _, _, T, off in json.loads(b[4:4 + n]) if T]


def load_stereo_dev_samples(per_slice: int = 12):
    """Generate real stereo log-probs on split='dev' (CPU onnxruntime) when no .bin files are supplied."""
    import onnxruntime as ort
    import evalkit, sim_stereo, sim_stereo_v5

    sets = evalkit.load_sets("dev")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ROOT / "models/pentop-v4-stereo.onnx"), so, providers=["CPUExecutionProvider"])
    in_dim = sess.get_inputs()[0].shape[2]
    sim_mod = sim_stereo_v5 if isinstance(in_dim, int) and in_dim >= 18 else sim_stereo
    out = []
    for wild in (False, True):
        for name in ("new_phrases", "everyday_stitched", "penpal"):
            got = 0
            for i, (_, _, draw) in enumerate(sets[name]):
                feat = sim_mod.eval_sample(draw, 9000 + i, wild=wild)
                if feat is None:
                    continue
                lp = sess.run(["log_probs"], {"features": feat[None, :, :].astype(np.float32)})[0][0, :(len(feat) + 1) // 2]
                out.append(lp)
                got += 1
                if got >= per_slice:
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--max-per-set", type=int, default=90)
    ap.add_argument("--per-slice", type=int, default=12, help="dev samples per (view, slice) when no .bin files given")
    a = ap.parse_args()

    X = []
    if a.files:
        for f in a.files:
            seen = Counter()
            for s, l in read_bin(f):
                seen[s] += 1
                if seen[s] <= a.max_per_set:
                    X.append(l)
    else:
        X = load_stereo_dev_samples(per_slice=a.per_slice)

    stereo_meta = json.loads((ROOT / "models/pentop-v4-stereo-meta.json").read_text(encoding="utf-8"))
    stereo_prof = stereo_meta.get("decoder", {})
    assert stereo_prof, "models/pentop-v4-stereo-meta.json is missing a 'decoder' profile"
    profiles = {
        "default": {},
        "stereo": stereo_prof,
    }
    if stereo_prof.get("entropyGateMin", 1.0) >= 1.0:
        profiles["entropy_gated"] = {
            **stereo_prof,
            "entropyGateMin": 0.8,
            "entropyRef": stereo_prof.get("entropyRef", 0.75),
        }

    lx = WordLexicon(ROOT / "models/lexicon-50k.json")
    py_res = {}
    for pname, prof in profiles.items():
        t0 = time.time()
        py_s = [beam_nbest(l, lx, **prof)[0] for l in X]
        pyms = (time.time() - t0) * 1000 / len(X)
        py_p = [
            "/".join(read_passage([[X[i], X[i + 1]], [X[i + 2], X[i + 3]]], lx, leverSharpness=1, **prof)[0])
            for i in range(0, len(X) - 3, 4)
        ]
        py_res[pname] = (py_s, py_p, pyms)

    with tempfile.TemporaryDirectory() as d:
        h = json.dumps([len(l) for l in X]).encode()
        h += b" " * (-len(h) % 4)
        Path(d, "x.bin").write_bytes(struct.pack("<I", len(h)) + h + b"".join(l.astype("<f4").tobytes() for l in X))
        Path(d, "t.mjs").write_text(JS)
        proc = subprocess.run(
            ["node", d + "/t.mjs", str(ROOT), d + "/x.bin", json.dumps(profiles)],
            check=True, capture_output=True, text=True,
        )
        r = json.loads(proc.stdout)

    ok = True
    print(f"node lexicon load: {r['loadMs']} ms | tested {len(X)} lines across {len(profiles)} profiles")
    for pname, prof in profiles.items():
        py_s, py_p, pyms = py_res[pname]
        jr = r["results"][pname]
        same = sum(p[1] == j[0] for p, j in zip(py_s, jr["single"]))
        drift = max(abs(p[0] - j[1]) for p, j in zip(py_s, jr["single"]))
        same2 = sum(p == j for p, j in zip(py_p, jr["pairs"]))
        print(f"\n[{pname}] opts={json.dumps(prof)}")
        print(f"  single readings: {same}/{len(X)} identical, largest score difference {drift:.1e}")
        print(f"  passages:        {same2}/{len(py_p)} identical")
        print(f"  node median/p95/max: {jr['ms']} ms/line; passage {jr['cms']} ms | python: {pyms:.0f} ms/line")
        if same != len(X) or same2 != len(py_p):
            ok = False
            for idx, (p, j) in enumerate(zip(py_s, jr["single"])):
                if p[1] != j[0]:
                    print(f"  MISMATCH single[{idx}]: py={p[1]!r} ({p[0]:.6f}) vs js={j[0]!r} ({j[1]:.6f})")
                    break
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
