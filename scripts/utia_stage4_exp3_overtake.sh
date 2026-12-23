#!/usr/bin/env bash
set -euo pipefail

# GATE 4 EXP3 OVERTAKE SUITE + EXP4 (UTIA):
# Reproduces the full Figure-5 "boost -> handover -> overtake -> converge to near-optimal"
# curve on Pong (800k steps, train_freq=2, lr=1.5e-4, buffer=500k, multi-step online H_0,
# periodic Q_Scratch eval every 25k steps) and Breakout (500k steps), plus Exp 4 robustness.
#
# Runs Seed 0 FIRST so the overtake curve can be verified immediately before Seeds 1 & 2 finish.
#
# Env toggles:
#   GPUS="0 1"        GPU IDs on this server
#   SEEDS="0 1 2"     Seeds to run in order
#   RUN_EXP4="1"      Run Exp 4 (4 degraded Pong WMs + 3-seed exp1b) before Exp 3 (0 to skip)
#   WM_PONG / WM_BOWLING / WM_BREAKOUT  Checkpoint overrides
#
# Usage:
#   GPUS="0 1" bash scripts/utia_stage4_exp3_overtake.sh
source .venv/bin/activate
mkdir -p runs/atari_exps/gate4_exp3_overtake runs/atari_exps/gate4 runs/atari_wms/pong_fracs logs reports/gate4_exp3_overtake

read -ra GPU_LIST <<< "${GPUS:-0 1}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }
MAX_JOBS=$(( ${#GPU_LIST[@]} * 2 ))
SLOT_PIDS=()

SEEDS="${SEEDS:-0 1 2}"
RUN_EXP4="${RUN_EXP4:-1}"
WM_PONG="${WM_PONG:-runs/atari_wms/pong/world_model.pt}"
WM_BOWLING="${WM_BOWLING:-runs/atari_wms/bowling/world_model.pt}"
WM_BREAKOUT="${WM_BREAKOUT:-runs/atari_wms/breakout/world_model.pt}"

echo "Exp 3 Overtake config: GPUS='${GPUS:-0 1}' SEEDS='$SEEDS' RUN_EXP4=$RUN_EXP4"
echo "  WM_PONG=$WM_PONG | WM_BOWLING=$WM_BOWLING | WM_BREAKOUT=$WM_BREAKOUT"

wait_for_slot() {
  while true; do
    for (( s=0; s<MAX_JOBS; s++ )); do
      local pid="${SLOT_PIDS[$s]:-}"
      if [ -z "$pid" ]; then
        FREE_SLOT=$s
        return
      fi
      if ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid"
        SLOT_PIDS[$s]=""
        FREE_SLOT=$s
        return
      fi
    done
    sleep 1
  done
}

drain_slots() {
  for (( s=0; s<MAX_JOBS; s++ )); do
    local pid="${SLOT_PIDS[$s]:-}"
    if [ -n "$pid" ]; then
      wait "$pid"
      SLOT_PIDS[$s]=""
    fi
  done
}

# Stage A: Exp 4 Model-Imperfection Robustness Curve (Pong WMs on 5%, 15%, 30%, 60% data)
if [ "$RUN_EXP4" = "1" ]; then
  FRAC_IDX=0
  for FRAC in 0.05 0.15 0.30 0.60; do
    if [ ! -f "runs/atari_wms/pong_fracs/f_${FRAC}/world_model.pt" ]; then
      wait_for_slot
      GPU=$(gpu_for "$FRAC_IDX")
      FRAC_IDX=$(( FRAC_IDX + 1 ))
      CUDA_VISIBLE_DEVICES=$GPU python scripts/03_train_world_model.py \
        --replay runs/atari_sources/pong/replay.npz \
        --out-dir "runs/atari_wms/pong_fracs/f_${FRAC}" \
        --name "H_pong_${FRAC}" --data-fraction "$FRAC" --total-steps 30000 \
        --amp-mode auto --diagnostic-horizon 40 \
        > "logs/g4_wm_frac_${FRAC}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  done
  drain_slots

  for FRAC in 0.05 0.15 0.30 0.60; do
    for SEED in 0 1 2; do
      for SEL in value_error value_aware_lcb; do
        OUT="runs/atari_exps/gate4/exp4_frac${FRAC}_${SEL}_s${SEED}.json"
        if [ -f "$OUT" ]; then continue; fi
        wait_for_slot
        GPU=$(gpu_for "$FREE_SLOT")
        CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
          --experiment exp1b --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" --episodes 15 \
          --q-opt runs/atari_sources/pong/q_best.pt \
          --q-partial runs/atari_sources/pong/q_partial.pt \
          --q-other runs/atari_sources/bowling/q_best.pt \
          --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
          --h-target "runs/atari_wms/pong_fracs/f_${FRAC}/world_model.pt" \
          --h-other "$WM_BOWLING" \
          --out-path "$OUT" \
          > "logs/g4_exp4_${FRAC}_${SEL}_s${SEED}.log" 2>&1 &
        SLOT_PIDS[$FREE_SLOT]=$!
      done
    done
  done
  drain_slots
fi

# Stage B: Exp 3 Overtake Suite (seed-by-seed so Seed 0 completes FIRST!)
COMMON_EXP3=(
  --experiment exp3 --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 16
  --episodes 5000
  --q0-buffer-capacity 500000 --q0-train-freq 2 --q0-lr 1.5e-4 --q0-eval-every 25000
  --exp3-eps-start 0.15 --exp3-eps-end 0.02 --exp3-eps-decay-steps 100000
)

for SEED in $SEEDS; do
  # Pong (800k steps; fixed0 reference only needs 150k steps)
  for SPEC in "fixed:0:fixed0:150000:" "fixed:1:fixed1:800000:" "value_aware_lcb:0:onlineH0_value_aware_lcb:800000:--online-h0 --h0-multistep" "value_error:0:onlineH0_value_error:800000:--online-h0 --h0-multistep" "naive_td:0:naive_td:800000:"; do
    IFS=: read -r SEL FIDX TAG MAXS EXTRA <<< "$SPEC"
    OUT="runs/atari_exps/gate4_exp3_overtake/exp3_pong_${TAG}_s${SEED}.json"
    if [ -f "$OUT" ]; then continue; fi
    wait_for_slot
    GPU=$(gpu_for "$FREE_SLOT")
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      "${COMMON_EXP3[@]}" --max-steps "$MAXS" --selector "$SEL" --fixed-index "$FIDX" --seed "$SEED" \
      --target-env PongNoFrameskip-v4 \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --h-target "$WM_PONG" \
      $EXTRA \
      --out-path "$OUT" \
      > "logs/g4_ov_pong_${TAG}_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  done

  # Breakout (500k steps; fixed0 reference only needs 150k steps)
  for SPEC in "fixed:0:fixed0:150000:" "fixed:1:fixed1:500000:" "value_aware_lcb:0:onlineH0_value_aware_lcb:500000:--online-h0 --h0-multistep" "value_error:0:onlineH0_value_error:500000:--online-h0 --h0-multistep"; do
    IFS=: read -r SEL FIDX TAG MAXS EXTRA <<< "$SPEC"
    OUT="runs/atari_exps/gate4_exp3_overtake/exp3_breakout_${TAG}_s${SEED}.json"
    if [ -f "$OUT" ]; then continue; fi
    wait_for_slot
    GPU=$(gpu_for "$FREE_SLOT")
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      "${COMMON_EXP3[@]}" --max-steps "$MAXS" --selector "$SEL" --fixed-index "$FIDX" --seed "$SEED" \
      --target-env BreakoutNoFrameskip-v4 \
      --q-partial runs/atari_sources/breakout/q_partial.pt \
      --h-target "$WM_BREAKOUT" \
      $EXTRA \
      --out-path "$OUT" \
      > "logs/g4_ov_breakout_${TAG}_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  done
  drain_slots
done

python scripts/06_analyze_runs.py --runs-dir runs/atari_exps/gate4_exp3_overtake --out-dir reports/gate4_exp3_overtake
echo "Exp 3 Overtake Suite + Exp 4 complete! Inspect reports/gate4_exp3_overtake/report.md."
