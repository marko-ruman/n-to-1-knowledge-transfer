#!/usr/bin/env bash
set -euo pipefail

# GATE 5 EXPLORE EXP3 / EXP5 OVERTAKE SUITE (UTIA):
# Non-JSRL, non-CQL handover using decaying episode-level Q_Scratch exploration
# (p_exp: 0.45 -> 0.0) and separate action-level epsilon (eps_src=0.02, eps_q0: 0.25 -> 0.02),
# while keeping value_aware_lcb 100% untouched on all exploitation episodes (and 100% of
# episodes once p_exp decays to 0.0).
#
# Launches Pong lcb + Breakout d=1 lcb FIRST so both flagship overtake curves produce
# 25k..150k q0_eval checkpoints immediately even on a 1-GPU server (emu).
#
# Env toggles:
#   GPUS="0"          GPU IDs on this server (e.g. "0" on emu, "0 1" on kasuar/lachtan)
#   SEEDS="0"         Seeds to run in order (verify s0 first, then "0 1 2")
#   RUN_EXP5="1"      Run Breakout d=1 cross-difficulty bootstrapping (3 sources + Q_Scratch)
#   RUN_VE="1"        Run value_error ablation on Pong with identical exploration schedule
#   WM_PONG / WM_BREAKOUT / WM_BOWLING  Checkpoint overrides
#
# Usage:
#   GPUS="0" SEEDS="0" bash scripts/utia_stage5_exp3_explore_overtake.sh
source .venv/bin/activate
mkdir -p runs/atari_exps/gate5_explore_overtake logs reports/gate5_explore_overtake

read -ra GPU_LIST <<< "${GPUS:-0}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }
MAX_JOBS=$(( ${#GPU_LIST[@]} * 2 ))
SLOT_PIDS=()

SEEDS="${SEEDS:-0}"
RUN_EXP5="${RUN_EXP5:-1}"
RUN_VE="${RUN_VE:-1}"
WM_PONG="${WM_PONG:-runs/atari_wms/pong/world_model.pt}"
WM_BREAKOUT="${WM_BREAKOUT:-runs/atari_wms/breakout/world_model.pt}"
WM_BOWLING="${WM_BOWLING:-runs/atari_wms/bowling/world_model.pt}"

echo "Gate 5 Explore Exp3/Exp5 Overtake config: GPUS='${GPUS:-0}' SEEDS='$SEEDS' RUN_EXP5=$RUN_EXP5 RUN_VE=$RUN_VE"
echo "  WM_PONG=$WM_PONG | WM_BREAKOUT=$WM_BREAKOUT | WM_BOWLING=$WM_BOWLING"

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
  --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 16
  --episodes 5000
  --q0-buffer-capacity 500000 --q0-train-freq 2 --q0-lr 1.5e-4 --q0-eval-every 25000
  --online-h0 --h0-multistep
  --exp3-eps-start 0.02 --exp3-eps-end 0.02 --exp3-eps-decay-steps 1
)

for SEED in $SEEDS; do
  # 1) Pong value_aware_lcb (onlineH0, 800k, p_exp 0.45->0.0 over 350k, eps_q0 0.25->0.02 over 200k)
  OUT="runs/atari_exps/gate5_explore_overtake/exp3_pong_explore_onlineH0_lcb_s${SEED}.json"
  if [ ! -f "$OUT" ]; then
    wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      "${COMMON_BASE[@]}" --experiment exp3 --selector value_aware_lcb --max-steps 800000 --seed "$SEED" \
      --q0-explore-ep-start 0.45 --q0-explore-ep-end 0.0 --q0-explore-ep-decay-steps 350000 \
      --q0-action-eps-start 0.25 --q0-action-eps-end 0.02 --q0-action-eps-decay-steps 200000 \
      --target-env PongNoFrameskip-v4 \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --h-target "$WM_PONG" \
      --out-path "$OUT" \
      > "logs/g5_ex_pong_onlineH0_lcb_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  fi

  # 2) Breakout d=1 cross-difficulty bootstrapping (3 sources + Q_Scratch, onlineH0, 500k)
  if [ "$RUN_EXP5" = "1" ]; then
    OUT="runs/atari_exps/gate5_explore_overtake/exp5_boot_explore_onlineH0_lcb_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        "${COMMON_BASE[@]}" --experiment exp5 --exp5-with-scratch --selector value_aware_lcb --max-steps 500000 --seed "$SEED" \
        --q0-explore-ep-start 0.45 --q0-explore-ep-end 0.0 --q0-explore-ep-decay-steps 250000 \
        --q0-action-eps-start 0.25 --q0-action-eps-end 0.02 --q0-action-eps-decay-steps 150000 \
        --target-env BreakoutNoFrameskip-v4 --env-mode 0 --env-difficulty 1 \
        --switch-qs runs/atari_sources/breakout/q_best.pt runs/atari_sources/pong/q_best.pt runs/atari_sources/bowling/q_best.pt \
        --switch-hs "$WM_BREAKOUT" "$WM_PONG" "$WM_BOWLING" \
        --out-path "$OUT" \
        > "logs/g5_ex_exp5_boot_onlineH0_lcb_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  fi

  # 3) Pong value_error ablation with identical exploration schedule
  if [ "$RUN_VE" = "1" ]; then
    OUT="runs/atari_exps/gate5_explore_overtake/exp3_pong_explore_onlineH0_ve_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        "${COMMON_BASE[@]}" --experiment exp3 --selector value_error --max-steps 800000 --seed "$SEED" \
        --q0-explore-ep-start 0.45 --q0-explore-ep-end 0.0 --q0-explore-ep-decay-steps 350000 \
        --q0-action-eps-start 0.25 --q0-action-eps-end 0.02 --q0-action-eps-decay-steps 200000 \
        --target-env PongNoFrameskip-v4 \
        --q-partial runs/atari_sources/pong/q_partial.pt \
        --h-target "$WM_PONG" \
        --out-path "$OUT" \
        > "logs/g5_ex_pong_onlineH0_ve_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  fi

  drain_slots
done

python scripts/06_analyze_runs.py --runs-dir runs/atari_exps/gate5_explore_overtake --out-dir reports/gate5_explore_overtake
echo "Gate 5 Explore Exp3/Exp5 Overtake complete! Inspect reports/gate5_explore_overtake/report.md."
