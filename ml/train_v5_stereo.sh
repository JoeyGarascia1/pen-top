#!/usr/bin/env bash
# PenTop v5-Stereo — One-Command Morning Training, Export & Decoder Tune (8 GB Apple Silicon M1 MPS)
#
# Usage:
#   bash ml/train_v5_stereo.sh              # default: 150 min (2.5 hr) full run
#   MINUTES=180 bash ml/train_v5_stereo.sh  # 3 hr extended run
#   RESUME=1 bash ml/train_v5_stereo.sh     # resume an interrupted run cleanly
set -euo pipefail

cd "$(dirname "$0")/.."

MINUTES="${MINUTES:-150}"
OUT_DIR="${OUT_DIR:-ml/data/runs_v4/pentop_v5_stereo_sc_rope}"
FRESH_FLAG="--fresh"
if [[ "${RESUME:-0}" == "1" ]]; then
  FRESH_FLAG=""
fi

echo "=== PenTop v5-Stereo Training Run (${MINUTES} min on Apple Silicon MPS) ==="
echo "Data: ml/data/packed (469k drawings / 98.6M pts: BRUSH + 50k PenPal + PluColl + UNIPEN + MathWriting + UJI)"
echo "Model: 18-ch, T=640, 12-Conv + SC-CTC(4,8) + Interleaved RoPE-Attn(6) + 2-Tail RoPE-Attn + SwiGLU + LayerNorm"
echo "Objective: CTC + multi-tap SC-CTC (0.3) + pen-down (0.3) + fixed CR-CTC (0.2, --frames 4096)"

# Keep Mac awake ONLY for the duration of this script; guaranteed cleanup on exit or Ctrl+C!
caffeinate -i -s -w $$ &
CAFF_PID=$!
trap 'kill "${CAFF_PID}" 2>/dev/null || true' EXIT

MODEL_CFG='{"hidden":288,"blocks":12,"norm":"ln","tail":"attn","tail_layers":2,"heads":4,"inter_ctc":[4,8],"sc_ctc":true,"rope":true,"swiglu":true,"interleave_attn":[6]}'

python3 ml/train_v4.py \
  --out "${OUT_DIR}" \
  --minutes "${MINUTES}" \
  --epoch-samples 20000 \
  --frames 4096 \
  --workers 2 \
  --sim sim_stereo_v5 \
  --data loader_v4 \
  --lr 0.0012 \
  --warmup 0.06 \
  --final-lr 0.02 \
  --ema 0.9985 \
  --inter 0.3 \
  --pen 0.3 \
  --cr 0.2 \
  --mem 0.6 \
  --model "${MODEL_CFG}" \
  --warm "" \
  --log-every 60 \
  ${FRESH_FLAG}

echo ""
echo "=== Copying best checkpoint & exporting FP16 ONNX (T=640, 18-ch) ==="
cp "${OUT_DIR}/best.pt" ml/checkpoints/pentop_v5_stereo_best.pt

# Preserve existing stereo decoder block across export, then re-tune on dev if tune_stereo_decoder.py supports v5
PREV_DECODER="$(python3 -c "import json, pathlib; p=pathlib.Path('models/pentop-v4-stereo-meta.json'); d=json.loads(p.read_text()).get('decoder') if p.exists() else None; print(json.dumps(d) if d else '')")"

python3 ml/export_v4.py \
  --ckpt ml/checkpoints/pentop_v5_stereo_best.pt \
  --out models/pentop-v4-stereo.onnx \
  --steps 640 \
  --step-ratio 0.16 \
  --version v5-stereo

if [[ -n "${PREV_DECODER}" ]]; then
  python3 -c "
import json, pathlib, sys
p = pathlib.Path('models/pentop-v4-stereo-meta.json')
m = json.loads(p.read_text())
m['decoder'] = json.loads(sys.argv[1])
p.write_text(json.dumps(m, indent=2) + '\n')
" "${PREV_DECODER}"
fi

echo ""
echo "=== Retuning Stereo Decoder Strictly on Dev Split ==="
python3 ml/tune_stereo_decoder.py --sim sim_stereo_v5 || true

echo ""
echo "=== DONE! PenTop v5-Stereo exported to models/pentop-v4-stereo.onnx ==="
echo "Next: start \`node server.mjs\`, test in Chrome, record your 50 stereo clips, and run:"
echo "  python3 ml/finetune_personal.py --stereo"
