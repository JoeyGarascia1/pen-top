#!/usr/bin/env python3
"""
Checks that `ml/beam_search.py` and `js/neural-worker.js` give BIT-FOR-BIT identical text & scores
on the same log-probabilities across:
  - `default` (mono defaults)
  - `stereo` (profile from `models/pentop-v4-stereo-meta.json`)
  - `entropy_gated` (`entropyGateMin < 1.0`)
  - `bigram_num` (word bigram LM `models/wordlm.bin` + 0-KB geometric `<NUM>` + temperature pass-through)

Also tests synthetic `<NUM>` / word-bigram / trailing-space / OOV-char guard stress cases,
passage multi-reading fusion (`read_passage` / `readPassage`), and `analyzeLineUncertainty`
(word-level Tsallis entropy alpha=1/3 + CTC Viterbi alignment + WCN top-5 alternatives).

  python3 ml/test_decoder_parity.py                           # runs on live CPU ONNX stereo dev samples
  python3 ml/test_decoder_parity.py runs/lp/*.bin [--max-per-set 90]
"""
import argparse, json, struct, subprocess, sys, tempfile, time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))
from beam_search import WordLexicon, beam_nbest, ctc_text_logprob, read_passage  # noqa: E402
from model import VOCAB  # noqa: E402

JS = r"""
import fs from 'node:fs'; import path from 'node:path'; import { pathToFileURL } from 'node:url';
const [root, bin, profilesJson] = process.argv.slice(-3);
const profiles = JSON.parse(profilesJson);
globalThis.self = { addEventListener() {} };
globalThis.fetch = async (u) => {
  const full = root + u;
  if (!fs.existsSync(full)) return { ok: false, status: 404 };
  const buf = fs.readFileSync(full);
  return {
    ok: true,
    json: async () => JSON.parse(buf.toString('utf8')),
    arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength),
  };
};
const mod = path.join(path.dirname(bin), 'worker.mjs'); // the real worker file, plus exports
const workerSrc = fs.readFileSync(root + '/js/neural-worker.js', 'utf8')
  .replace(/from '\.\/([^']+)'/g, (_, f) => `from '${pathToFileURL(path.join(root, 'js', f)).href}'`);
fs.writeFileSync(mod, workerSrc +
  '\nexport { beamNBest, readPassage, ensureLexiconLoaded, ctcTextLogProb, analyzeLineUncertainty };' +
  ' export const lm = () => languageModel; export const setVocab = (v) => (vocab = v);');
const api = await import(pathToFileURL(mod)), b = fs.readFileSync(bin), n = b.readUInt32LE(0), T = JSON.parse(b.subarray(4, 4 + n));
const f = new Float32Array(b.buffer.slice(b.byteOffset + 4 + n)); let off = 0;
const t0 = performance.now(); await api.ensureLexiconLoaded(); const loadMs = performance.now() - t0, lm = api.lm();
api.setVocab(JSON.parse(fs.readFileSync(root + '/models/pentop-v4-stereo-meta.json')).vocab);
const R = T.map((t) => { const r = { lpData: f.subarray(off, off + t * 39), T: t, C: 39 }; off += t * 39; return r; });
const q = (a, p) => +a.slice().sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * p))].toFixed(2);
const results = {};
for (const [name, prof] of Object.entries(profiles)) {
  const ms = [], cms = [];
  const single = R.map((r) => {
    const s = performance.now();
    const nb = api.beamNBest(r.lpData, r.T, 39, lm, prof);
    ms.push(performance.now() - s);
    return [nb[0].text, nb[0].score, nb.length];
  });
  const pairs = [];
  for (let i = 0; i + 3 < R.length; i += 4) {
    const s = performance.now();
    pairs.push(api.readPassage([[R[i], R[i + 1]], [R[i + 2], R[i + 3]]], lm, { ...prof, leverSharpness: 1 }).texts.join('/'));
    cms.push(performance.now() - s);
  }
  results[name] = { single, pairs, ms: [q(ms, .5), q(ms, .95), q(ms, .999)], cms: cms.length ? [q(cms, .5), q(cms, .95), q(cms, .999)] : [] };
}

// OOV char safety check (must NEVER produce NaN)
lm.setMix(0.75, 0.12, 0.75, 0.45);
const oovLmLp = lm.textLogProb('hello @#!? world 48');
const oovCtcLp = api.ctcTextLogProb(R[0].lpData, R[0].T, 39, 'hello @#!? 48', lm);

// Calibrated Tsallis (blank-marginalized inverse Hill diversity + target posterior) math verification
function makeSynFrame(probsMap) {
  const arr = new Float32Array(39);
  const pSum = Object.values(probsMap).reduce((a, b) => a + b, 0);
  const rest = Math.max(1e-7, (1 - pSum) / Math.max(1, 39 - Object.keys(probsMap).length));
  for (let c = 0; c < 39; c++) arr[c] = Math.log(probsMap[c] ?? rest);
  return arr;
}
function synReading(frames) {
  const lpData = new Float32Array(frames.length * 39);
  frames.forEach((fr, i) => lpData.set(fr, i * 39));
  return { lpData, T: frames.length, C: 39 };
}
const cA = lm.sym['a'], cB = lm.sym['b'];
const sharpR = synReading([makeSynFrame({ 0: 0.99 }), makeSynFrame({ [cA]: 0.96, 0: 0.02 }), makeSynFrame({ 0: 0.99 })]);
const tie2R = synReading([makeSynFrame({ 0: 0.99 }), makeSynFrame({ [cA]: 0.49, [cB]: 0.49, 0: 0.01 }), makeSynFrame({ 0: 0.99 })]);
const blankForcedR = synReading([makeSynFrame({ 0: 0.99 }), makeSynFrame({ 0: 0.92, [cA]: 0.03, [cB]: 0.03 }), makeSynFrame({ 0: 0.99 })]);
const lmOverrideR = synReading([makeSynFrame({ 0: 0.99 }), makeSynFrame({ [cB]: 0.95, [cA]: 0.03, 0: 0.01 }), makeSynFrame({ 0: 0.99 })]);
const tsallisCalib = {
  sharp: api.analyzeLineUncertainty(sharpR, 'a', [], null, { temperature: 1 })[0],
  tie2: api.analyzeLineUncertainty(tie2R, 'a', [], null, { temperature: 1 })[0],
  blankForced: api.analyzeLineUncertainty(blankForcedR, 'a', [], null, { temperature: 1 })[0],
  lmOverride: api.analyzeLineUncertainty(lmOverrideR, 'a', [], null, { temperature: 1 })[0],
};

// Uncertainty (Tsallis alpha=1/3 + CTC Viterbi + WCN top-5) check & timing on real readings
const uProf = profiles.bigram_num || profiles.stereo || {};
const uMs = [];
let uTotalWords = 0, uFlagged = 0, uBad = 0;
let uSample = null;
for (let i = 0; i < Math.min(R.length, 48); i++) {
  const r = R[i];
  const nb = api.beamNBest(r.lpData, r.T, 39, lm, uProf);
  const tU = performance.now();
  const words = api.analyzeLineUncertainty(r, nb[0].text, nb.slice(0, 24), lm, uProf);
  uMs.push(performance.now() - tU);
  const joined = words.map((w) => w.text).join(' ');
  const expText = nb[0].text.trim().toUpperCase().replace(/\s+/g, ' ');
  if (joined !== expText) uBad++;
  for (const w of words) {
    uTotalWords++;
    if (w.flagged) uFlagged++;
    if (!Number.isFinite(w.conf) || w.conf < 0 || w.conf > 1) uBad++;
    if (!Number.isFinite(w.wcnProb) || w.wcnProb < 0 || w.wcnProb > 1) uBad++;
    if (!Array.isArray(w.alts) || w.alts.length < 1 || w.alts.length > 5) uBad++;
    const pSum = w.alts.reduce((a, b) => a + b.prob, 0);
    if (!Number.isFinite(pSum) || Math.abs(pSum - 1) > 0.01) uBad++;
    const uniq = new Set(w.alts.map((a) => a.text));
    if (uniq.size !== w.alts.length) uBad++;
    if (w.alts[0].text !== w.text) uBad++;
  }
  if (!uSample && words.length >= 2) uSample = { text: expText, words };
}

console.log(JSON.stringify({
  loadMs: Math.round(loadMs),
  lexiconSize: lm.size,
  bigramSize: lm.bigramSize,
  oovSafe: Number.isFinite(oovLmLp) && Number.isFinite(oovCtcLp),
  oovLmLp,
  oovCtcLp,
  uncertainty: {
    ms: [q(uMs, .5), q(uMs, .95), q(uMs, .999)],
    totalWords: uTotalWords,
    flagged: uFlagged,
    errors: uBad,
    sample: uSample,
    tsallisCalib,
  },
  results,
}));
"""


def read_bin(fn):
    b = Path(fn).read_bytes()
    n = struct.unpack("<I", b[:4])[0]
    data = np.frombuffer(b, "<f4", offset=4 + n)
    return [(s, data[off:off + T * 39].reshape(T, 39)) for s, _, _, T, off in json.loads(b[4:4 + n]) if T]


def make_synthetic_stress_samples() -> list[tuple[str, np.ndarray]]:
    """
    Synthetic log-prob sequences exercising:
      1. Geometric <NUM> digit state ("page 48", "flight 1975", "call 867 5309")
      2. Word bigram disambiguation ("coffee shop" vs ambiguous 's'/'c', "front door", "chapter 9")
      3. Trailing-space +gamma bias & N-best dedup ("hello " vs "hello")
      4. OOV proper names ("priya", "tucson") remaining uncorrupted
    """
    c2i = {c: i for i, c in enumerate(VOCAB)}
    rng = np.random.default_rng(42)

    def synth_lp(text: str, conf: float = 3.2, ambig_map: dict[int, tuple[str, float]] | None = None, trail_space: bool = False):
        # 3 frames per char + 1 blank between chars
        rows = []
        def blank_row():
            v = rng.normal(-3.0, 0.25, 39)
            v[0] = 2.8
            v -= np.log(np.exp(v).sum())
            return v
        rows.append(blank_row())
        for idx, ch in enumerate(text):
            cid = c2i[ch]
            for _ in range(2):
                v = rng.normal(-3.5, 0.25, 39)
                v[0] = -1.2
                v[cid] = conf
                if ambig_map and idx in ambig_map:
                    alt_c, alt_v = ambig_map[idx]
                    v[c2i[alt_c]] = alt_v
                v -= np.log(np.exp(v).sum())
                rows.append(v)
            rows.append(blank_row())
        if trail_space:
            # Ambiguous trailing space vs blank at end of line (exercises effNc & dedup!)
            for _ in range(2):
                v = rng.normal(-4.0, 0.2, 39)
                v[0] = 0.0
                v[1] = -0.05
                v -= np.log(np.exp(v).sum())
                rows.append(v)
        return np.asarray(rows, dtype=np.float32)

    return [
        ("num_page_48", synth_lp("check page 48 for chapter 9", conf=2.5, ambig_map={11: ("a", 2.1), 26: ("g", 2.2)})),
        ("num_flight_1975", synth_lp("flight 1975 leaves gate 6", conf=2.6, ambig_map={7: ("l", 2.3), 10: ("s", 2.1)})),
        ("num_phone_867", synth_lp("call 867 5309 before 12", conf=2.5)),
        ("bigram_coffee_shop", synth_lp("at the coffee shop", conf=2.4, ambig_map={14: ("c", 2.45)})),
        ("bigram_front_door", synth_lp("lock the front door", conf=2.4, ambig_map={15: ("b", 2.45)})),
        ("trailing_space", synth_lp("hello world", conf=3.0, trail_space=True)),
        ("oov_name_priya", synth_lp("meet priya in tucson", conf=3.4)),
    ]


def load_stereo_dev_samples(per_slice: int = 12):
    """Generate real stereo log-probs on split='dev' (CPU onnxruntime) when no .bin files are supplied."""
    import onnxruntime as ort
    import evalkit, sim_stereo, sim_stereo_v6

    sets = evalkit.load_sets("dev")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(ROOT / "models/pentop-v4-stereo.onnx"), so, providers=["CPUExecutionProvider"])
    in_dim = sess.get_inputs()[0].shape[2]
    sim_mod = sim_stereo_v6 if isinstance(in_dim, int) and in_dim >= 18 else sim_stereo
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
    ap.add_argument("--per-slice", type=int, default=10, help="dev samples per (view, slice) when no .bin files given")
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

    stress = make_synthetic_stress_samples()
    stress_offset = len(X)
    X.extend(lp for _, lp in stress)

    stereo_meta = json.loads((ROOT / "models/pentop-v4-stereo-meta.json").read_text(encoding="utf-8"))
    stereo_prof = stereo_meta.get("decoder", {})
    assert stereo_prof, "models/pentop-v4-stereo-meta.json is missing a 'decoder' profile"
    mono_meta = json.loads((ROOT / "models/pentop-ctc-meta.json").read_text(encoding="utf-8"))
    mono_prof = mono_meta.get("decoder", {})
    assert mono_prof, "models/pentop-ctc-meta.json is missing a 'decoder' profile"
    profiles = {
        "default": {},
        "stereo": stereo_prof,
        "mono": mono_prof,
        "entropy_gated": {
            **stereo_prof,
            "entropyGateMin": 0.78,
            "entropyRef": stereo_prof.get("entropyRef", 0.75),
        },
        "bigram_num": {
            "temperature": 1.15,
            "alpha": 0.55,
            "beta": 0.0,
            "gamma": 1.5,
            "wordShare": 0.75,
            "floor": 0.12,
            "bigramWeight": 0.75,
            "eosWeight": 0.45,
            "entropyGateMin": 0.85,
            "entropyRef": 0.75,
        },
    }

    lx = WordLexicon(ROOT / "models/lexicon-50k.json")
    assert lx.bigram_size > 0, "Expected models/wordlm.bin to load cleanly in Python WordLexicon"

    # Python OOV char safety check
    lx.set_mix(0.75, 0.12, 0.75, 0.45)
    py_oov_lm = lx.text_logprob("hello @#!? world 48")
    py_oov_ctc = ctc_text_logprob(X[0], "hello @#!? 48")
    assert np.isfinite(py_oov_lm) and np.isfinite(py_oov_ctc), "Python OOV char safety failed!"

    py_res = {}
    for pname, prof in profiles.items():
        t0 = time.time()
        py_s = [beam_nbest(l, lx, **prof) for l in X]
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
    print(
        f"node lexicon load: {r['loadMs']} ms | vocab={r['lexiconSize']:,} | bigrams={r['bigramSize']:,} "
        f"(py={lx.bigram_size:,}) | tested {len(X)} lines ({stress_offset} real + {len(stress)} stress) across {len(profiles)} profiles"
    )
    if r["bigramSize"] != lx.bigram_size:
        print(f"ERROR: bigramSize mismatch js={r['bigramSize']} vs py={lx.bigram_size}")
        ok = False
    if not r["oovSafe"] or abs(r["oovLmLp"] - py_oov_lm) > 1e-9 or abs(r["oovCtcLp"] - py_oov_ctc) > 1e-6:
        print(f"ERROR: OOV safety/parity mismatch py=({py_oov_lm}, {py_oov_ctc}) js=({r['oovLmLp']}, {r['oovCtcLp']})")
        ok = False
    else:
        print(f"OOV char guard parity: OK (lm diff {abs(r['oovLmLp'] - py_oov_lm):.1e}, ctc diff {abs(r['oovCtcLp'] - py_oov_ctc):.1e})")

    for pname, prof in profiles.items():
        py_s, py_p, pyms = py_res[pname]
        jr = r["results"][pname]
        same = sum(p[0][1] == j[0] for p, j in zip(py_s, jr["single"]))
        drift = max(abs(p[0][0] - j[1]) for p, j in zip(py_s, jr["single"]))
        same_n = sum(len(p) == j[2] for p, j in zip(py_s, jr["single"]))
        same2 = sum(p == j for p, j in zip(py_p, jr["pairs"]))
        print(f"\n[{pname}] opts={json.dumps(prof)}")
        print(f"  single readings: {same}/{len(X)} identical, nbest-dedup count match {same_n}/{len(X)}, max score diff {drift:.1e}")
        print(f"  passages:        {same2}/{len(py_p)} identical")
        print(f"  node median/p95/max: {jr['ms']} ms/line; passage {jr['cms']} ms | python: {pyms:.1f} ms/line")
        if same != len(X) or same2 != len(py_p) or drift > 1e-7:
            ok = False
            for idx, (p, j) in enumerate(zip(py_s, jr["single"])):
                if p[0][1] != j[0] or abs(p[0][0] - j[1]) > 1e-7:
                    print(f"  MISMATCH single[{idx}]: py={p[0][1]!r} ({p[0][0]:.6f}) vs js={j[0]!r} ({j[1]:.6f})")
                    break
            for idx, (p, j) in enumerate(zip(py_p, jr["pairs"])):
                if p != j:
                    print(f"  MISMATCH passage[{idx}]: py={p!r} vs js={j!r}")
                    break

    print("\nSynthetic <NUM> / bigram / trailing-space / OOV stress outputs [bigram_num]:")
    bi_py = py_res["bigram_num"][0]
    for si, (sname, _) in enumerate(stress):
        nb = bi_py[stress_offset + si]
        uniq_texts = [t for _, t in nb]
        assert len(uniq_texts) == len(set(uniq_texts)), f"Duplicate text in N-best for {sname}!"
        print(f"  {sname:20s} -> {nb[0][1]!r} (score={nb[0][0]:.3f}, uniq_nbest={len(nb)})")

    u = r["uncertainty"]
    print(
        f"\nWord-level Tsallis(alpha=1/3) + WCN Top-5 check: "
        f"words={u['totalWords']}, flagged={u['flagged']} ({100.0 * u['flagged'] / max(1, u['totalWords']):.1f}%), "
        f"errors={u['errors']}, latency median/p95/max={u['ms']} ms/line"
    )
    if u["sample"]:
        print(f"  sample line: {u['sample']['text']!r}")
        for w in u["sample"]["words"][:4]:
            print(f"    {w}")
    if u["errors"] != 0:
        ok = False
    tc = u.get("tsallisCalib", {})
    if tc:
        s_c, t2_c, bf_c, lm_c = tc["sharp"]["conf"], tc["tie2"]["conf"], tc["blankForced"]["conf"], tc["lmOverride"]["conf"]
        print(f"Calibrated Tsallis check: sharp={s_c:.3f} (flagged={tc['sharp']['flagged']}) | 2-way tie={t2_c:.3f} (flagged={tc['tie2']['flagged']}) | blank-forced={bf_c:.3f} (flagged={tc['blankForced']['flagged']}) | LM-override={lm_c:.3f} (flagged={tc['lmOverride']['flagged']})")
        if not (s_c > 0.90 and not tc["sharp"]["flagged"] and 0.42 <= t2_c <= 0.56 and tc["tie2"]["flagged"] and bf_c < 0.25 and tc["blankForced"]["flagged"] and lm_c < 0.25 and tc["lmOverride"]["flagged"]):
            print("ERROR: calibrated Tsallis assertions failed!")
            ok = False

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
