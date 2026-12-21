#!/usr/bin/env bash
set -euo pipefail

# GATE 4A PILOT (UTIA): Fast diagnostic check of switching benchmarks & SI/SG WM quality
# before committing days of GPU time to full Gate 4 sweeps.
#   1) exp2a      : Pong <-> SpaceInvaders <-> StarGunner (30 eps, switch every 10)
#   2) exp2a_hard : 6 candidates (Opt + Partial per game) (30 eps, switch every 10)
#   3) exp2b      : Same-visuals Pong UP<->DOWN action swap (20 eps, switch every 10)
#
# Defaults to GPUS="1" so it runs safely on idle GPU 1 while H_breakout finishes on GPU 0.
# Usage: GPUS="1" bash scripts/utia_stage4a_pilot.sh   (or GPUS="0 1")
source .venv/bin/activate
mkdir -p runs/atari_exps/gate4a_pilot logs reports/gate4a_pilot

read -ra GPU_LIST <<< "${GPUS:-1}"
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

# 1) exp2a: Cross-game switching (Pong <-> SpaceInvaders <-> StarGunner)
for SEL in naive_td model_only sliding_bandit value_error value_aware_lcb; do
  OUT="runs/atari_exps/gate4a_pilot/exp2a_${SEL}_L60_s0.json"
  if [ -f "$OUT" ]; then continue; fi
  wait_for_slot
  GPU=$(gpu_for "$FREE_SLOT")
  CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
    --experiment exp2a --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed 0 \
    --episodes 30 --switch-every 10 \
    --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
    --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
    --switch-hs runs/atari_wms/pong/world_model.pt runs/atari_wms/space_invaders/world_model.pt runs/atari_wms/star_gunner/world_model.pt \
    --out-path "$OUT" \
    > "logs/g4a_exp2a_${SEL}_s0.log" 2>&1 &
  SLOT_PIDS[$FREE_SLOT]=$!
done

# 2) exp2a_hard: 6 candidates (Opt + Partial per game) — exposes model_only!
for SEL in model_only sliding_bandit value_error value_aware_lcb; do
  OUT="runs/atari_exps/gate4a_pilot/exp2a_hard_${SEL}_L60_s0.json"
  if [ -f "$OUT" ]; then continue; fi
  wait_for_slot
  GPU=$(gpu_for "$FREE_SLOT")
  CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
    --experiment exp2a_hard --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed 0 \
    --episodes 30 --switch-every 10 \
    --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
    --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
    --switch-partial-qs runs/atari_sources/pong/q_partial.pt runs/atari_sources/space_invaders/q_partial.pt runs/atari_sources/star_gunner/q_partial.pt \
    --switch-hs runs/atari_wms/pong/world_model.pt runs/atari_wms/space_invaders/world_model.pt runs/atari_wms/star_gunner/world_model.pt \
    --out-path "$OUT" \
    > "logs/g4a_exp2a_hard_${SEL}_s0.log" 2>&1 &
  SLOT_PIDS[$FREE_SLOT]=$!
done

# 3) exp2b: Same-visuals Pong UP<->DOWN action swap (exact involution)
for SEL in model_only sliding_bandit value_error value_aware_lcb; do
  OUT="runs/atari_exps/gate4a_pilot/exp2b_${SEL}_L60_s0.json"
  if [ -f "$OUT" ]; then continue; fi
  wait_for_slot
  GPU=$(gpu_for "$FREE_SLOT")
  CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
    --experiment exp2b --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed 0 \
    --episodes 20 --switch-every 10 \
    --target-env PongNoFrameskip-v4 \
    --q-opt runs/atari_sources/pong/q_best.pt \
    --h-target runs/atari_wms/pong/world_model.pt \
    --out-path "$OUT" \
    > "logs/g4a_exp2b_${SEL}_s0.log" 2>&1 &
  SLOT_PIDS[$FREE_SLOT]=$!
done

drain_slots
python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate4a_pilot
echo "Gate 4A Pilot complete! Inspect reports/gate4a_pilot/report.md"
