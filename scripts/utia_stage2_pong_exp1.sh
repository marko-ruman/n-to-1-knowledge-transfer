#!/usr/bin/env bash
set -euo pipefail

# GATE 2 (UTIA): Pong Exp 1A + 1B across all selectors & Horizon L sweep (3 seeds),
# then generate reports/gate2/ for tuning (w_s, w_r, w_M, beta, L).
source .venv/bin/activate
mkdir -p runs/atari_exps/gate2 logs reports/gate2

# 1) Exp 1A (Standard) and Exp 1B (Adversarial) across 6 selectors x 3 seeds (L=20)
for SEED in 0 1 2; do
  for EXP in exp1a exp1b; do
    for SEL in naive_td model_only sliding_bandit value_error model_return value_aware_lcb; do
      GPU=$((SEED % 2))
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment "$EXP" --selector "$SEL" --horizon-L 20 --select-every-k 4 --seed "$SEED" --episodes 20 \
        --q-opt runs/atari_sources/pong/q_best.pt \
        --q-partial runs/atari_sources/pong/q_partial.pt \
        --q-other runs/atari_sources/bowling/q_best.pt \
        --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
        --h-target runs/atari_wms/pong/world_model.pt \
        --h-other runs/atari_wms/bowling/world_model.pt \
        --out-path "runs/atari_exps/gate2/${EXP}_${SEL}_L20_s${SEED}.json" \
        > "logs/g2_${EXP}_${SEL}_L20_s${SEED}.log" 2>&1 &
    done
    wait
  done
done

# 2) Horizon sweep L in {1, 5, 10, 20, 40, 60} on Exp 1B (3 seeds)
for SEED in 0 1 2; do
  for L in 1 5 10 20 40 60; do
    GPU=$((L % 2))
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      --experiment exp1b --selector value_aware_lcb --horizon-L "$L" --select-every-k 4 --seed "$SEED" --episodes 15 \
      --q-opt runs/atari_sources/pong/q_best.pt \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --q-other runs/atari_sources/bowling/q_best.pt \
      --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
      --h-target runs/atari_wms/pong/world_model.pt \
      --h-other runs/atari_wms/bowling/world_model.pt \
      --out-path "runs/atari_exps/gate2/exp1b_lcb_L${L}_s${SEED}.json" \
      > "logs/g2_exp1b_lcb_L${L}_s${SEED}.log" 2>&1 &
  done
  wait
done

python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate2
echo "Gate 2 finished. Inspect reports/gate2/report.md before Gate 3."
