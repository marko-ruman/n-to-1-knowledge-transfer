#!/usr/bin/env bash
set -euo pipefail

# GATE 5 CLEAN FIGURE-5 EXP3 OVERTAKE SUITE (UTIA):
# Complements kasuar's utia_stage4_exp3_overtake.sh with ZERO filename collisions!
# Per seed (Seed 0 finishes FIRST):
#   1) exp3_pong_sharedH_value_aware_lcb  (800k, shared H_pong, eps 0.15->0.05 over 250k)
#   2) exp3_pong_sharedH_value_error      (800k, shared H_pong, eps 0.15->0.05 over 250k)
#   3) exp3_pong_jsrl                     (800k, JSRL Uchendu 2023 baseline; matches stage5_defense_extras.sh)
#   4) exp3_pong_onlineH0_eps250k_value_aware_lcb (800k, multi-step online H_0, eps 0.15->0.05 over 250k)
#
# Optional: RUN_BREAKOUT=1 also runs sharedH value_aware_lcb + jsrl on Breakout (500k).
#
# Usage:
#   GPUS="0 1" bash scripts/utia_stage5_exp3_clean_overtake.sh
source .venv/bin/activate
mkdir -p runs/atari_exps/gate4_exp3_overtake logs reports/gate4_exp3_overtake

read -ra GPU_LIST <<< "${GPUS:-0 1}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }
MAX_JOBS=$(( ${#GPU_LIST[@]} * 2 ))
SLOT_PIDS=()

SEEDS="${SEEDS:-0 1 2}"
RUN_BREAKOUT="${RUN_BREAKOUT:-0}"
WM_PONG="${WM_PONG:-runs/atari_wms/pong/world_model.pt}"
WM_BREAKOUT="${WM_BREAKOUT:-runs/atari_wms/breakout/world_model.pt}"

echo "Gate 5 Clean Exp 3 Overtake config: GPUS='${GPUS:-0 1}' SEEDS='$SEEDS' RUN_BREAKOUT=$RUN_BREAKOUT"
echo "  WM_PONG=$WM_PONG | WM_BREAKOUT=$WM_BREAKOUT"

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

COMMON_BASE=(
  --experiment exp3 --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 16
  --episodes 5000
  --q0-buffer-capacity 500000 --q0-train-freq 2 --q0-lr 1.5e-4 --q0-eval-every 25000
)

for SEED in $SEEDS; do
  # 1) Shared H_pong: value_aware_lcb (matches original Paper F Fig. 5 + extended exploration)
  OUT="runs/atari_exps/gate4_exp3_overtake/exp3_pong_sharedH_value_aware_lcb_s${SEED}.json"
  if [ ! -f "$OUT" ]; then
    wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      "${COMMON_BASE[@]}" --max-steps 800000 --selector value_aware_lcb --seed "$SEED" \
      --exp3-eps-start 0.15 --exp3-eps-end 0.05 --exp3-eps-decay-steps 250000 \
      --target-env PongNoFrameskip-v4 \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --h-target "$WM_PONG" \
      --out-path "$OUT" \
      > "logs/g5_ov_pong_sharedH_lcb_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  fi

  # 2) Shared H_pong: value_error
  OUT="runs/atari_exps/gate4_exp3_overtake/exp3_pong_sharedH_value_error_s${SEED}.json"
  if [ ! -f "$OUT" ]; then
    wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      "${COMMON_BASE[@]}" --max-steps 800000 --selector value_error --seed "$SEED" \
      --exp3-eps-start 0.15 --exp3-eps-end 0.05 --exp3-eps-decay-steps 250000 \
      --target-env PongNoFrameskip-v4 \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --h-target "$WM_PONG" \
      --out-path "$OUT" \
      > "logs/g5_ov_pong_sharedH_ve_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  fi

  # 3) JSRL baseline (matches utia_stage5_defense_extras.sh jsrl stage filename & args!)
  OUT="runs/atari_exps/gate4_exp3_overtake/exp3_pong_jsrl_s${SEED}.json"
  if [ ! -f "$OUT" ]; then
    wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      "${COMMON_BASE[@]}" --max-steps 800000 --selector jsrl \
      --jsrl-init-horizon 600 --jsrl-horizon-step 60 --jsrl-eval-episodes 10 \
      --exp3-eps-start 0.15 --exp3-eps-end 0.02 --exp3-eps-decay-steps 100000 \
      --seed "$SEED" \
      --target-env PongNoFrameskip-v4 \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --h-target "$WM_PONG" \
      --out-path "$OUT" \
      > "logs/g5_exp3_pong_jsrl_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  fi

  # 4) Online multi-step H_0 with extended exploration (fixes early eps starvation during H_0 warmup)
  OUT="runs/atari_exps/gate4_exp3_overtake/exp3_pong_onlineH0_eps250k_value_aware_lcb_s${SEED}.json"
  if [ ! -f "$OUT" ]; then
    wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      "${COMMON_BASE[@]}" --max-steps 800000 --selector value_aware_lcb \
      --online-h0 --h0-multistep \
      --exp3-eps-start 0.15 --exp3-eps-end 0.05 --exp3-eps-decay-steps 250000 \
      --seed "$SEED" \
      --target-env PongNoFrameskip-v4 \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --h-target "$WM_PONG" \
      --out-path "$OUT" \
      > "logs/g5_ov_pong_onlineH0_eps250k_lcb_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  fi

  if [ "$RUN_BREAKOUT" = "1" ]; then
    OUT="runs/atari_exps/gate4_exp3_overtake/exp3_breakout_sharedH_value_aware_lcb_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        "${COMMON_BASE[@]}" --max-steps 500000 --selector value_aware_lcb --seed "$SEED" \
        --exp3-eps-start 0.15 --exp3-eps-end 0.05 --exp3-eps-decay-steps 250000 \
        --target-env BreakoutNoFrameskip-v4 \
        --q-partial runs/atari_sources/breakout/q_partial.pt \
        --h-target "$WM_BREAKOUT" \
        --out-path "$OUT" \
        > "logs/g5_ov_breakout_sharedH_lcb_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
    OUT="runs/atari_exps/gate4_exp3_overtake/exp3_breakout_jsrl_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        "${COMMON_BASE[@]}" --max-steps 500000 --selector jsrl \
        --jsrl-init-horizon 250 --jsrl-horizon-step 25 --jsrl-eval-episodes 10 \
        --exp3-eps-start 0.15 --exp3-eps-end 0.02 --exp3-eps-decay-steps 100000 \
        --seed "$SEED" \
        --target-env BreakoutNoFrameskip-v4 \
        --q-partial runs/atari_sources/breakout/q_partial.pt \
        --h-target "$WM_BREAKOUT" \
        --out-path "$OUT" \
        > "logs/g5_exp3_breakout_jsrl_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  fi

  drain_slots
done

python scripts/06_analyze_runs.py --runs-dir runs/atari_exps/gate4_exp3_overtake --out-dir reports/gate4_exp3_overtake
echo "Gate 5 Clean Exp 3 Overtake complete! Inspect reports/gate4_exp3_overtake/report.md."
