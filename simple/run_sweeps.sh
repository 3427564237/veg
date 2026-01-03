#!/usr/bin/env bash
set -euo pipefail

# Batch experiments for veg_tf2_mat.py.
# - Uses the current best baseline (val_loss monitors + basic aug) and varies ONE knob at a time.
# - After each run, generates history.png via simple.plot_history.

ROOT="/workspace"
PY="python3 -u"
TRAIN_MAT="$ROOT/try/train.mat"
VAL_MAT="$ROOT/try/val.mat"
TEST_MAT="$ROOT/try/test.mat"
OUT_BASE="$ROOT/simple"

# Baseline (matches simple/best_model/args.json as of now)
BASE_ARGS=(
  --train-mat "$TRAIN_MAT"
  --val-mat "$VAL_MAT"
  --test-mat "$TEST_MAT"
  --epochs 60
  --batch-size 64
  --learning-rate 1e-3
  --l2 1e-4
  --dropout-rate 0.2
  --conv-dropout-rate 0.1
  --label-smoothing 0.05
  --augment basic
  --early-stop
  --early-stop-monitor val_loss
  --early-stop-patience 8
  --lr-schedule plateau
  --reduce-lr-monitor val_loss
  --reduce-lr-patience 2
  --reduce-lr-factor 0.5
  --reduce-lr-min 1e-6
)

run_one() {
  local name="$1"; shift
  local out_dir="$OUT_BASE/$name"

  echo "============================================================"
  echo "Run: $name"
  echo "Out: $out_dir"

  rm -rf "$out_dir"
  $PY "$OUT_BASE/veg_tf2_mat.py" "${BASE_ARGS[@]}" --out-dir "$out_dir" "$@"

  # Always generate plot
  $PY -m simple.plot_history --history "$out_dir/history.json" --out "$out_dir/history.png"
}

# 1) Learning rate sweeps (only change --learning-rate)
run_one model_sweep_lr_7e4 --learning-rate 7e-4
run_one model_sweep_lr_1p5e3 --learning-rate 1.5e-3

# 2) Regularization micro-tuning (only change one knob)
run_one model_sweep_cd_0p08 --conv-dropout-rate 0.08
run_one model_sweep_cd_0p12 --conv-dropout-rate 0.12
run_one model_sweep_l2_5e5 --l2 5e-5
run_one model_sweep_l2_2e4 --l2 2e-4

# 3) More aggressive ReduceLROnPlateau (change patience/factor only)
run_one model_sweep_plateau_p1_f03 --reduce-lr-patience 1 --reduce-lr-factor 0.3

echo "============================================================"
echo "All sweeps done. Check folders under: $OUT_BASE/model_sweep_*"
