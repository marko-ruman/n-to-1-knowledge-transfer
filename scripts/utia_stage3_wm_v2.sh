#!/usr/bin/env bash
set -euo pipefail

# GATE 3 v2 (UTIA): Train upgraded World Model v2 checkpoints into separate *_v2 dirs
# without overwriting existing v1 checkpoints.
# Automatically uses bf16 on Ampere/Ada/Lovelace (A5000/L40S/A100) and fp16+GradScaler
# on Turing GPUs (RTX 2080 Ti on kasuar).
#
# Usage: GPUS="0 1" bash scripts/utia_stage3_wm_v2.sh   (or GPUS="0")
source .venv/bin/activate
mkdir -p runs/atari_wms logs reports/wm_v2

read -ra GPU_LIST <<< "${GPUS:-0 1}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }

COMMON_V2_ARGS=(
  --arch-version v2
  --base-channels 48
  --total-steps 80000
  --motion-weight 20.0
  --foreground-weight 8.0
  --static-clip 0.0
  --smooth-l1-beta 0.005
  --bptt-chunk 4
  --reward-class-weights 1.5,0.8,1.5
  --calibrate-reward-logits
  --p-ss-max 0.80
  --amp-mode auto
  --diagnostic-horizon 40
)

# Round 1: Breakout v2 (GPU 0) + SpaceInvaders v2 (GPU 1) in parallel
if [ ! -f runs/atari_wms/breakout_v2/world_model.pt ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
    --replay runs/atari_sources/breakout/replay.npz \
    --extra-replay runs/atari_sources/breakout/replay_explore.npz --extra-prob 0.25 \
    --out-dir runs/atari_wms/breakout_v2 \
    --name H_breakout_v2 \
    "${COMMON_V2_ARGS[@]}" \
    > logs/g3_wm_breakout_v2.log 2>&1 &
fi

if [ ! -f runs/atari_wms/space_invaders_v2/world_model.pt ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/03_train_world_model.py \
    --replay runs/atari_sources/space_invaders/replay.npz \
    --extra-replay runs/atari_sources/space_invaders/replay_explore.npz --extra-prob 0.25 \
    --out-dir runs/atari_wms/space_invaders_v2 \
    --name H_si_v2 \
    "${COMMON_V2_ARGS[@]}" \
    > logs/g3_wm_si_v2.log 2>&1 &
fi
wait

# Round 2: StarGunner v2 (GPU 0)
if [ ! -f runs/atari_wms/star_gunner_v2/world_model.pt ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
    --replay runs/atari_sources/star_gunner/replay.npz \
    --extra-replay runs/atari_sources/star_gunner/replay_explore.npz --extra-prob 0.25 \
    --out-dir runs/atari_wms/star_gunner_v2 \
    --name H_sg_v2 \
    "${COMMON_V2_ARGS[@]}" \
    > logs/g3_wm_sg_v2.log 2>&1
fi

python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/wm_v2
echo "World Model v2 training finished. Inspect reports/wm_v2/report.md and gifs/."
