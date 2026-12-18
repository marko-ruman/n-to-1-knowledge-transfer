#!/usr/bin/env bash
set -euo pipefail

# GATE 3 (UTIA): Train remaining Atari sources (SpaceInvaders, StarGunner, Breakout)
# and their World Models, then generate reports/gate3/.
# Usage: GPUS="0" bash scripts/utia_stage3_all_sources.sh   (or GPUS="0 1")
source .venv/bin/activate
mkdir -p runs/atari_sources runs/atari_wms logs reports/gate3

read -ra GPU_LIST <<< "${GPUS:-0}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }

# 1) Train SpaceInvaders and StarGunner (CleanRL + 3-step Double DQN)
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/02_train_dqn.py \
  --env-id SpaceInvadersNoFrameskip-v4 --out-dir runs/atari_sources/space_invaders \
  --target-update-freq 250 --n-step 3 --loss-type mse --lr 1e-4 --adam-eps 1e-8 \
  --buffer-capacity 500000 --learning-starts 50000 --eps-decay-steps 500000 --eps-end 0.02 \
  --total-steps 3000000 --partial-step 400000 \
  > logs/g3_dqn_si.log 2>&1 &

CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/02_train_dqn.py \
  --env-id StarGunnerNoFrameskip-v4 --out-dir runs/atari_sources/star_gunner \
  --target-update-freq 250 --n-step 3 --loss-type mse --lr 1e-4 --adam-eps 1e-8 \
  --buffer-capacity 500000 --learning-starts 50000 --eps-decay-steps 500000 --eps-end 0.02 \
  --total-steps 3000000 --partial-step 400000 \
  > logs/g3_dqn_sg.log 2>&1 &
wait

# 2) Train Breakout for Exp 3 second-game bootstrapping (uses FireResetEnv automatically)
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/02_train_dqn.py \
  --env-id BreakoutNoFrameskip-v4 --out-dir runs/atari_sources/breakout \
  --target-update-freq 250 --n-step 3 --loss-type mse --lr 1e-4 --adam-eps 1e-8 \
  --buffer-capacity 500000 --learning-starts 50000 --eps-decay-steps 500000 --eps-end 0.02 \
  --total-steps 3000000 --partial-target-raw 25.0 \
  > logs/g3_dqn_breakout.log 2>&1

# 3) Train World Models (up to 2 concurrent per GPU)
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
  --replay runs/atari_sources/space_invaders/replay.npz --out-dir runs/atari_wms/space_invaders \
  --name H_si --diagnostic-horizon 40 > logs/g3_wm_si.log 2>&1 &

CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/03_train_world_model.py \
  --replay runs/atari_sources/star_gunner/replay.npz --out-dir runs/atari_wms/star_gunner \
  --name H_sg --diagnostic-horizon 40 > logs/g3_wm_sg.log 2>&1 &
wait

CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
  --replay runs/atari_sources/breakout/replay.npz --out-dir runs/atari_wms/breakout \
  --name H_breakout --diagnostic-horizon 40 > logs/g3_wm_breakout.log 2>&1

python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate3
echo "Gate 3 finished. Inspect reports/gate3/report.md before Gate 4."
