#!/usr/bin/env bash
set -euo pipefail

# Preserves completed Bowling DQN (runs/atari_sources/bowling/), retrains Pong with
# fixed Dueling Double DQN (1k-update target sync, eps=1e-8), trains H_pong (+ H_bowling
# if missing), trains Q_Bad_Consistent, and generates reports/gate1/.
# Usage: GPUS="0" bash scripts/utia_rerun_pong.sh
source .venv/bin/activate
mkdir -p runs/atari_sources runs/atari_wms logs reports/gate1

read -ra GPU_LIST <<< "${GPUS:-0}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }

# 1) Retrain Pong Dueling Double DQN (early-stops once eval_raw >= 19.5 twice)
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/02_train_dqn.py \
  --env-id PongNoFrameskip-v4 --out-dir runs/atari_sources/pong \
  --dueling --target-update-freq 1000 --adam-eps 1e-8 \
  --total-steps 1500000 --buffer-capacity 150000 --eps-decay-steps 250000 \
  --eval-every 25000 --partial-target-raw 0.0 --stop-eval-raw 19.5 \
  > logs/g1_dqn_pong_v2.log 2>&1

# 2) Train H_pong (and H_bowling if not already finished)
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
  --replay runs/atari_sources/pong/replay.npz --out-dir runs/atari_wms/pong \
  --name H_pong --diagnostic-horizon 40 \
  > logs/g1_wm_pong.log 2>&1 &

if [ ! -f runs/atari_wms/bowling/world_model.pt ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/03_train_world_model.py \
    --replay runs/atari_sources/bowling/replay.npz --out-dir runs/atari_wms/bowling \
    --name H_bowling --diagnostic-horizon 40 \
    > logs/g1_wm_bowling.log 2>&1 &
fi
wait

# 3) Train Pong FQE Q_Bad_Consistent distractor
CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/04_train_bad_consistent.py \
  --replay runs/atari_sources/pong/replay.npz \
  --out-path runs/atari_sources/pong/q_bad_consistent.pt \
  > logs/g1_fqe_pong.log 2>&1

# 4) Build Gate-1 Feedback Pack
python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate1
echo "Gate 1 (Pong rerun) finished! Copy reports/gate1/ back to your laptop."
