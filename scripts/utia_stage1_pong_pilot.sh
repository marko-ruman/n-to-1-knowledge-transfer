#!/usr/bin/env bash
set -euo pipefail

# GATE 1 (UTIA Pilot): Train Pong + Bowling DQNs, Pong + Bowling World Models,
# Pong FQE Q_Bad_Consistent, and compile reports/gate1/ for review.
# Usage: GPUS="0" bash scripts/utia_stage1_pong_pilot.sh   (or GPUS="0 1")
source .venv/bin/activate
mkdir -p runs/atari_sources runs/atari_wms logs reports/gate1

read -ra GPU_LIST <<< "${GPUS:-0}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }

# 1) Train Pong and Bowling 3-step Double-DQNs in parallel
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/02_train_dqn.py \
  --env-id PongNoFrameskip-v4 --out-dir runs/atari_sources/pong \
  --target-update-freq 250 --n-step 3 --loss-type mse --lr 1e-4 --adam-eps 1e-8 \
  --total-steps 2000000 --buffer-capacity 500000 --learning-starts 50000 \
  --eps-decay-steps 500000 --eps-end 0.02 --eval-every 25000 \
  --partial-target-raw 0.0 --stop-eval-raw 19.5 \
  > logs/g1_dqn_pong.log 2>&1 &

CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/02_train_dqn.py \
  --env-id BowlingNoFrameskip-v4 --out-dir runs/atari_sources/bowling \
  --target-update-freq 250 --n-step 3 --loss-type mse --lr 1e-4 --adam-eps 1e-8 \
  --total-steps 2000000 --buffer-capacity 500000 --learning-starts 50000 \
  --eps-decay-steps 500000 --eps-end 0.02 --partial-step 300000 \
  > logs/g1_dqn_bowling.log 2>&1 &
wait

# 2) Train Pong and Bowling SimPLe-UNet World Models + K=40 diagnostic GIFs
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
  --replay runs/atari_sources/pong/replay.npz --out-dir runs/atari_wms/pong \
  --name H_pong --diagnostic-horizon 40 \
  > logs/g1_wm_pong.log 2>&1 &

CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/03_train_world_model.py \
  --replay runs/atari_sources/bowling/replay.npz --out-dir runs/atari_wms/bowling \
  --name H_bowling --diagnostic-horizon 40 \
  > logs/g1_wm_bowling.log 2>&1 &
wait

# 3) Train Pong FQE Q_Bad_Consistent distractor
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/04_train_bad_consistent.py \
  --env-id PongNoFrameskip-v4 \
  --replay runs/atari_sources/pong/replay.npz \
  --out-path runs/atari_sources/pong/q_bad_consistent.pt \
  > logs/g1_fqe_pong.log 2>&1

# 4) Generate Gate-1 Feedback Pack
python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate1
echo "Gate 1 finished. Copy reports/gate1/ back to your laptop for inspection before Gate 2."
