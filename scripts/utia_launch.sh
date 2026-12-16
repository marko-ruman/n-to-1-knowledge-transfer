#!/usr/bin/env bash
set -euo pipefail

# Parallel 2-GPU launcher for UTIA panda / kajman (2x NVIDIA L40S 48GB)
source .venv/bin/activate
mkdir -p runs/atari_sources runs/atari_wms runs/atari_exps logs

# Phase 1: Train 4 Atari Double-DQN sources in parallel (2 per GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/02_train_dqn.py --env-id PongNoFrameskip-v4 --out-dir runs/atari_sources/pong --total-steps 1500000 --partial-step 200000 > logs/dqn_pong.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python scripts/02_train_dqn.py --env-id BowlingNoFrameskip-v4 --out-dir runs/atari_sources/bowling --total-steps 2000000 --partial-step 300000 > logs/dqn_bowling.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/02_train_dqn.py --env-id SpaceInvadersNoFrameskip-v4 --out-dir runs/atari_sources/space_invaders --total-steps 3000000 --partial-step 400000 > logs/dqn_si.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/02_train_dqn.py --env-id StarGunnerNoFrameskip-v4 --out-dir runs/atari_sources/star_gunner --total-steps 3000000 --partial-step 400000 > logs/dqn_sg.log 2>&1 &
wait

# Phase 2: Train 4 SimPLe-UNet World Models H_i in parallel (2 per GPU)
CUDA_VISIBLE_DEVICES=0 python scripts/03_train_world_model.py --replay runs/atari_sources/pong/replay.npz --out-dir runs/atari_wms/pong --name H_pong > logs/wm_pong.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python scripts/03_train_world_model.py --replay runs/atari_sources/bowling/replay.npz --out-dir runs/atari_wms/bowling --name H_bowling > logs/wm_bowling.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/03_train_world_model.py --replay runs/atari_sources/space_invaders/replay.npz --out-dir runs/atari_wms/space_invaders --name H_si > logs/wm_si.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python scripts/03_train_world_model.py --replay runs/atari_sources/star_gunner/replay.npz --out-dir runs/atari_wms/star_gunner --name H_sg > logs/wm_sg.log 2>&1 &
wait

# Phase 3: Train Q_Bad_Consistent adversarial distractor on Pong
CUDA_VISIBLE_DEVICES=0 python scripts/04_train_bad_consistent.py --replay runs/atari_sources/pong/replay.npz --out-path runs/atari_sources/pong/q_bad_consistent.pt > logs/fqe_pong.log 2>&1

# Phase 4: Multi-seed N-to-1 Transfer Sweeps (example across selectors and L)
for SEED in 0 1 2 3 4; do
  for SEL in naive_td model_only sliding_bandit value_error model_return value_aware_lcb; do
    GPU=$((SEED % 2))
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      --experiment exp1b --selector "$SEL" --horizon-L 20 --seed "$SEED" --episodes 30 \
      --q-opt runs/atari_sources/pong/q_best.pt \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --q-other runs/atari_sources/bowling/q_best.pt \
      --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
      --h-target runs/atari_wms/pong/world_model.pt \
      --h-other runs/atari_wms/bowling/world_model.pt \
      --out-path "runs/atari_exps/exp1b_${SEL}_s${SEED}.json" \
      > "logs/exp1b_${SEL}_s${SEED}.log" 2>&1 &
  done
  wait
done
