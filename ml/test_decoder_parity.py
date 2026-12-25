#!/usr/bin/env python3
"""
Checks that ml/beam_search.py and js/neural-worker.js give identical text on the same log-probabilities.

  python3 ml/test_decoder_parity.py runs/lp/*.bin [--max-per-set 90]

The .bin files come from ml/dump_logprobs.py. Runs of four consecutive readings are
also treated as a two-line passage read with two levers, to test read_passage(). Needs node.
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
const [root, bin] = process.argv.slice(-2);
globalThis.self = { addEventListener() {} };
globalThis.fetch = async (u) => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(root + u)) });
const mod = path.join(path.dirname(bin), 'worker.mjs'); // the real worker file, plus exports
fs.writeFileSync(mod, fs.readFileSync(root + '/js/neural-worker.js', 'utf8') +
  '\nexport { beamNBest, readPassage, ensureLexiconLoaded }; export const lm = () => languageModel; export const setVocab = (v) => (vocab = v);');
const api = await import(pathToFileURL(mod)), b = fs.readFileSync(bin), n = b.readUInt32LE(0), T = JSON.parse(b.subarray(4, 4 + n));
const f = new Float32Array(b.buffer.slice(b.byteOffset + 4 + n)); let off = 0;
const t0 = performance.now(); await api.ensureLexiconLoaded(); const loadMs = performance.now() - t0, lm = api.lm();
api.setVocab(JSON.parse(fs.readFileSync(root + '/models/pentop-ctc-meta.json')).vocab);
const R = T.map((t) => { const r = { lpData: f.subarray(off, off + t * 39), T: t, C: 39 }; off += t * 39; return r; }), ms = [], cms = [];
const single = R.map((r) => { const s = performance.now(), x = api.beamNBest(r.lpData, r.T, 39, lm)[0]; ms.push(performance.now() - s); return [x.text, x.score]; });
const pairs = []; for (let i = 0; i + 3 < R.length; i += 4) { const s = performance.now(); pairs.push(api.readPassage([[R[i], R[i + 1]], [R[i + 2], R[i + 3]]], lm, { leverSharpness: 1 }).texts.join('/')); cms.push(performance.now() - s); }
const q = (a, p) => +a.sort((x, y) => x - y)[Math.floor(a.length * p)].toFixed(1);
console.log(JSON.stringify({ single, pairs, loadMs: Math.round(loadMs), ms: [q(ms, .5), q(ms, .95), q(ms, .999)], cms: [q(cms, .5), q(cms, .95), q(cms, .999)] }));
"""


def read_bin(fn):
    b = Path(fn).read_bytes()
    n = struct.unpack("<I", b[:4])[0]
    data = np.frombuffer(b, "<f4", offset=4 + n)
    return [(s, data[off:off + T * 39].reshape(T, 39)) for s, _, _, T, off in json.loads(b[4:4 + n]) if T]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--max-per-set", type=int, default=90)
    a = ap.parse_args()
    X = []
    for f in a.files:
        seen = Counter()
        for s, l in read_bin(f):
            seen[s] += 1
            if seen[s] <= a.max_per_set:
                X.append(l)
    lx = WordLexicon(ROOT / "models/lexicon-50k.json")
    t0 = time.time()
    py = [beam_nbest(l, lx)[0] for l in X]
    pyms = (time.time() - t0) * 1000 / len(X)
    pairs = ["/".join(read_passage([[X[i], X[i + 1]], [X[i + 2], X[i + 3]]], lx, leverSharpness=1)[0]) for i in range(0, len(X) - 3, 4)]
    with tempfile.TemporaryDirectory() as d:
        h = json.dumps([len(l) for l in X]).encode()
        h += b" " * (-len(h) % 4)
        Path(d, "x.bin").write_bytes(struct.pack("<I", len(h)) + h + b"".join(l.astype("<f4").tobytes() for l in X))
        Path(d, "t.mjs").write_text(JS)
        r = json.loads(subprocess.run(["node", d + "/t.mjs", str(ROOT), d + "/x.bin"], check=True, capture_output=True, text=True).stdout)
    same = sum(p[1] == j[0] for p, j in zip(py, r["single"]))
    drift = max(abs(p[0] - j[1]) for p, j in zip(py, r["single"]))
    same2 = sum(p == j for p, j in zip(pairs, r["pairs"]))
    print(f"single readings: {same}/{len(X)} identical, largest score difference {drift:.1e}")
    print(f"passages:        {same2}/{len(pairs)} identical")
    print(f"node: load {r['loadMs']} ms; per line median/p95/max {r['ms']} ms; whole two-line, two-lever passage {r['cms']} ms.  python: {pyms:.0f} ms/line")
    sys.exit(0 if same == len(X) and same2 == len(pairs) else 1)


if __name__ == "__main__":
    main()
