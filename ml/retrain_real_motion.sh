#!/usr/bin/env bash
# Continue training the PenTop base models on wide ranges of hand motion, writing speed, tracking gaps and tracker drift
# (ml/hand_motion.py, ml/sim_stereo_v6.py, ml/plug_v4r.py). It needs the Mac for itself: close the browser.
#
#   bash ml/retrain_real_motion.sh v5          # two cameras, 240 min = about 220,000 lines at the measured 15.4 lines/s on an M1
#   bash ml/retrain_real_motion.sh v4          # one camera,  120 min = about 270,000 lines at the measured 36-39 lines/s
#   bash ml/retrain_real_motion.sh both        # v5, then v4: about 6 h 20 min with exports, e.g. overnight
#   MINUTES=60 bash ml/retrain_real_motion.sh v5
#
# Safe to stop (Ctrl+C, sleep, crash): run the same command again and it continues from the last checkpoint (saved every 3 min).
# FRESH=1 starts over. To train longer after it finished, pass a larger MINUTES (the learning rate then rises again a little).
# It never touches the live models. Candidates land in models/candidates/. The last lines print how to test and install them.
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT="${1:-both}"
FRESH_FLAG=""; [[ "${FRESH:-0}" == "1" ]] && FRESH_FLAG="--fresh"
RUNS=ml/data/runs_v4; OUT=models/candidates; mkdir -p "$OUT"
[[ -f ml/data/packed/index.pkl ]] || { echo "Training data missing: run  python3 ml/loader_v4.py --prepare"; exit 1; }
FREE_GB=$(df -g . | awk 'NR==2 {print $4}'); (( FREE_GB >= 2 )) || { echo "Need 2 GB of free disk, have ${FREE_GB}"; exit 1; }
if command -v caffeinate >/dev/null; then caffeinate -i -s -w $$ & fi     # stays awake only while this script runs

train_v5() {
  python3 ml/train_v4.py --out "$RUNS/pentop_v6_stereo" --minutes "${MINUTES:-240}" --dev-lines 100 --epoch-samples 30000 --frames 3584 --workers 2 \
    --sim sim_stereo_v6 --data loader_v4 --lr 4e-4 --warmup 0.05 --final-lr 0.02 --ema 0.998 --inter 0.3 --pen 0.3 --cr 0 --mem 0.6 --log-every 120 \
    --model '{"hidden":288,"blocks":12,"norm":"ln","tail":"attn","tail_layers":2,"heads":4,"inter_ctc":[4,8],"sc_ctc":true,"rope":true,"swiglu":true,"interleave_attn":[6]}' \
    --warm ml/checkpoints/pentop_v5_stereo_best.pt $FRESH_FLAG
  export_model "$RUNS/pentop_v6_stereo/best.pt" pentop-v4-stereo 640 0.16 v6-stereo
}
train_v4() {
  PENTOP_V4_STEPS="${V4_STEPS:-448}" python3 ml/train_v4.py --out "$RUNS/pentop_v4r_mono" --minutes "${MINUTES:-120}" --dev-lines 100 --epoch-samples 40000 --frames 6000 --workers 2 \
    --sim plug_v4r --data loader_v4 --lr 6e-4 --warmup 0.05 --final-lr 0.02 --ema 0.998 --inter 0.3 --pen 0 --cr 0 --mem 0.6 --log-every 120 \
    --model '{"tail":"attn","tail_layers":2}' --warm ml/checkpoints/pentop_ctc_v4_best.pt $FRESH_FLAG
  export_model "$RUNS/pentop_v4r_mono/best.pt" pentop-ctc "${V4_STEPS:-448}" 0.19 v4r
}
export_model() {   # checkpoint, file name, steps, step ratio, version
  cp "models/$2-meta.json" "$OUT/$2-meta.json"      # export_v4.py keeps the tuned beam settings it finds here
  python3 ml/export_v4.py --ckpt "$1" --out "$OUT/$2.onnx" --steps "$3" --step-ratio "$4" --version "$5"
  local mode=--mono; [[ "$2" == *stereo* ]] && mode=--stereo
  echo
  echo "Candidate: $OUT/$2.onnx   Test it on your own lines (prints the score of the candidate, then of the live model, untouched):"
  echo "  python3 ml/finetune_personal.py $mode --score-only --base-ckpt $1"
  echo "  python3 ml/finetune_personal.py $mode --score-only"
  echo "Install it only if it reads your lines better:"
  local live=ml/checkpoints/pentop_ctc_v4_best.pt; [[ $mode == --stereo ]] && live=ml/checkpoints/pentop_v5_stereo_best.pt
  echo "  cp -n $live ${live%.pt}.before-retrain.pt; cp $1 $live && python3 ml/export_v4.py --ckpt $1 --out models/$2.onnx --steps $3 --step-ratio $4 --version $5"
}
case "$WHAT" in v5) train_v5;; v4) train_v4;; both) train_v5; train_v4;; *) echo "usage: $0 v5|v4|both"; exit 2;; esac
