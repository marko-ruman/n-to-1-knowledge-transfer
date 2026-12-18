#!/usr/bin/env bash
set -euo pipefail

# Retrains H_pong, H_bowling, and Q_Bad_Consistent from existing DQN replay.npz files
# (without re-running Pong or Bowling DQN), then builds reports/gate1/.
# Usage: GPUS="0" bash scripts/utia_rerun_wms.sh
source .venv/bin/activate
mkdir -p runs/atari_wms logs reports/gate1

read -ra GPU_LIST <<< "${GPUS:-0}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }

rm -rf runs/atari_wms/pong runs/atari_wms/bowling

CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
  --replay runs/atari_sources/pong/replay.npz --out-dir runs/atari_wms/pong \
  --name H_pong --diagnostic-horizon 40 \
  > logs/g1_wm_pong.log 2>&1 &

CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/03_train_world_model.py \
  --replay runs/atari_sources/bowling/replay.npz --out-dir runs/atari_wms/bowling \
  --name H_bowling --diagnostic-horizon 40 \
  > logs/g1_wm_bowling.log 2>&1 &

wait

CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/04_train_bad_consistent.py \
  --env-id PongNoFrameskip-v4 \
  --replay runs/atari_sources/pong/replay.npz \
  --out-path runs/atari_sources/pong/q_bad_consistent.pt \
  > logs/g1_fqe_pong.log 2>&1

python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate1
echo "Gate 1 (WMs + FQE) finished! Copy reports/gate1/ back to your laptop."
