#!/usr/bin/env bash
set -euo pipefail

# GATE 4 (UTIA): Full 5-seed Exp 2A, Exp 3 (Online H0), and Exp 4 (data-fraction robustness).
# Usage: GPUS="0" bash scripts/utia_stage4_full_sweeps.sh   (or GPUS="0 1")
source .venv/bin/activate
mkdir -p runs/atari_exps/gate4 runs/atari_wms/pong_fracs logs reports/gate4

read -ra GPU_LIST <<< "${GPUS:-0}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }
MAX_JOBS=$(( ${#GPU_LIST[@]} * 2 ))
SLOT_PIDS=()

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

# 1) Exp 2A (Cross-game switching: Pong <-> SpaceInvaders <-> StarGunner)
for SEED in 0 1 2 3 4; do
  for SEL in naive_td model_only sliding_bandit value_error value_aware_lcb; do
    OUT="runs/atari_exps/gate4/exp2a_${SEL}_s${SEED}.json"
    if [ -f "$OUT" ]; then continue; fi
    wait_for_slot
    GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      --experiment exp2a --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" \
      --episodes 90 --switch-every 30 \
      --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
      --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
      --switch-hs runs/atari_wms/pong/world_model.pt runs/atari_wms/space_invaders/world_model.pt runs/atari_wms/star_gunner/world_model.pt \
      --out-path "$OUT" \
      > "logs/g4_exp2a_${SEL}_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  done
done
drain_slots

# 2) Exp 3 (Bootstrapping on Pong with Online H0)
for SEED in 0 1 2 3 4; do
  for SEL in naive_td value_error value_aware_lcb; do
    OUT="runs/atari_exps/gate4/exp3_onlineH0_${SEL}_s${SEED}.json"
    if [ -f "$OUT" ]; then continue; fi
    wait_for_slot
    GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      --experiment exp3 --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" --episodes 120 --online-h0 \
      --target-env PongNoFrameskip-v4 \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --h-target runs/atari_wms/pong/world_model.pt \
      --out-path "$OUT" \
      > "logs/g4_exp3_${SEL}_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  done
done
drain_slots

# 3) Exp 4: Model-Imperfection Robustness Curve (train Pong WMs on 5%, 15%, 30%, 60% data)
for FRAC in 0.05 0.15 0.30 0.60; do
  if [ ! -f "runs/atari_wms/pong_fracs/f_${FRAC}/world_model.pt" ]; then
    CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
      --replay runs/atari_sources/pong/replay.npz \
      --out-dir "runs/atari_wms/pong_fracs/f_${FRAC}" \
      --name "H_pong_${FRAC}" --data-fraction "$FRAC" --total-steps 30000 --diagnostic-horizon 40 \
      > "logs/g4_wm_frac_${FRAC}.log" 2>&1
  fi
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
        --h-other runs/atari_wms/bowling/world_model.pt \
        --out-path "$OUT" \
        > "logs/g4_exp4_${FRAC}_${SEL}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done
  done
  drain_slots
done

python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate4
echo "Gate 4 complete! Copy reports/gate4/ back to your laptop."
