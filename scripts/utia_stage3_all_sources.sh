#!/usr/bin/env bash
set -euo pipefail

# GATE 3 (UTIA): Train remaining Atari sources (SpaceInvaders, StarGunner, Breakout)
# and their World Models, then generate reports/gate3/.
# Usage: GPUS="0" bash scripts/utia_stage3_all_sources.sh   (or GPUS="0 1")
source .venv/bin/activate
mkdir -p runs/atari_sources runs/atari_wms logs reports/gate3

read -ra GPU_LIST <<< "${GPUS:-0}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }

# 1) Train SpaceInvaders and StarGunner (CleanRL + 3-step Double DQN + 50k eps=0.35 WM explore replay)
if [ ! -f runs/atari_sources/space_invaders/replay_explore.npz ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/02_train_dqn.py \
    --env-id SpaceInvadersNoFrameskip-v4 --out-dir runs/atari_sources/space_invaders \
    --target-update-freq 250 --n-step 3 --loss-type mse --lr 1e-4 --adam-eps 1e-8 \
    --buffer-capacity 500000 --learning-starts 50000 --eps-decay-steps 500000 --eps-end 0.02 \
    --total-steps 3000000 --partial-step 400000 \
    --wm-explore-steps 50000 --wm-explore-eps 0.35 \
    > logs/g3_dqn_si.log 2>&1 &
fi

if [ ! -f runs/atari_sources/star_gunner/replay_explore.npz ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/02_train_dqn.py \
    --env-id StarGunnerNoFrameskip-v4 --out-dir runs/atari_sources/star_gunner \
    --target-update-freq 250 --n-step 3 --loss-type mse --lr 1e-4 --adam-eps 1e-8 \
    --buffer-capacity 500000 --learning-starts 50000 --eps-decay-steps 500000 --eps-end 0.02 \
    --total-steps 3000000 --partial-step 400000 \
    --wm-explore-steps 50000 --wm-explore-eps 0.35 \
    > logs/g3_dqn_sg.log 2>&1 &
fi
wait

# 2) Train Breakout for Exp 3 second-game bootstrapping (uses FireResetEnv automatically)
if [ ! -f runs/atari_sources/breakout/replay_explore.npz ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/02_train_dqn.py \
    --env-id BreakoutNoFrameskip-v4 --out-dir runs/atari_sources/breakout \
    --target-update-freq 250 --n-step 3 --loss-type mse --lr 1e-4 --adam-eps 1e-8 \
    --buffer-capacity 500000 --learning-starts 50000 --eps-decay-steps 500000 --eps-end 0.02 \
    --total-steps 3000000 --partial-target-raw 25.0 \
    --wm-explore-steps 50000 --wm-explore-eps 0.35 \
    > logs/g3_dqn_breakout.log 2>&1
fi

# 3) Train Upgraded World Models (exploratory 18-action replay, base_channels=48, 80k steps, p_ss_max=0.80)
if [ ! -f runs/atari_wms/space_invaders/world_model.pt ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
    --replay runs/atari_sources/space_invaders/replay.npz \
    --extra-replay runs/atari_sources/space_invaders/replay_explore.npz --extra-prob 0.25 \
    --out-dir runs/atari_wms/space_invaders \
    --name H_si --base-channels 48 --total-steps 80000 --motion-weight 10.0 \
    --reward-class-weights 1.5,0.8,1.5 --p-ss-max 0.80 --diagnostic-horizon 40 \
    > logs/g3_wm_si.log 2>&1 &
fi

if [ ! -f runs/atari_wms/star_gunner/world_model.pt ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 1) python scripts/03_train_world_model.py \
    --replay runs/atari_sources/star_gunner/replay.npz \
    --extra-replay runs/atari_sources/star_gunner/replay_explore.npz --extra-prob 0.25 \
    --out-dir runs/atari_wms/star_gunner \
    --name H_sg --base-channels 48 --total-steps 80000 --motion-weight 10.0 \
    --reward-class-weights 1.5,0.8,1.5 --p-ss-max 0.80 --diagnostic-horizon 40 \
    > logs/g3_wm_sg.log 2>&1 &
fi
wait

if [ ! -f runs/atari_wms/breakout/world_model.pt ]; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/03_train_world_model.py \
    --replay runs/atari_sources/breakout/replay.npz \
    --extra-replay runs/atari_sources/breakout/replay_explore.npz --extra-prob 0.25 \
    --out-dir runs/atari_wms/breakout \
    --name H_breakout --base-channels 48 --total-steps 80000 --motion-weight 10.0 \
    --reward-class-weights 1.5,0.8,1.5 --p-ss-max 0.80 --diagnostic-horizon 40 \
    > logs/g3_wm_breakout.log 2>&1
fi

python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate3
echo "Gate 3 finished. Inspect reports/gate3/report.md before Gate 4."
