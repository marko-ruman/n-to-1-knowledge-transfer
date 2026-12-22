#!/usr/bin/env bash
set -euo pipefail

# GATE 4 (UTIA): Full 3-seed switching, bootstrapping, and model-imperfection sweeps.
#   exp2a      : Pong <-> SpaceInvaders <-> StarGunner (60 eps = 2 full cycles, switch every 10)
#   exp2a_hard : 6 candidates (Opt + Partial per game) (60 eps = 2 full cycles, switch every 10)
#   exp2b      : Same-visuals Pong UP<->DOWN swap (40 eps = 2 full cycles, switch every 10)
#   exp3       : Online bootstrapping on Pong (shared + online H0) and Breakout (~250k steps)
#   exp4       : Pong data-fraction robustness curve (5%, 15%, 30%, 60%)
#
# Environment toggles:
#   GPUS="0 1"         GPU IDs on this server
#   USE_WM_V2=1        Use *_v2 world models for SI, SG, Breakout (0 = v1 default)
#   STAGES="all"       Space-separated subset, e.g. STAGES="exp2a exp2a_hard exp2b"
#   WM_PONG / WM_BOWLING / WM_SI / WM_SG / WM_BREAKOUT  Explicit checkpoint overrides
#
# Example split across two servers:
#   lachtan: GPUS="0 1" USE_WM_V2=1 STAGES="exp2a exp2a_hard exp2b" bash scripts/utia_stage4_full_sweeps.sh
#   kasuar : GPUS="0 1" USE_WM_V2=1 STAGES="exp3 exp4" bash scripts/utia_stage4_full_sweeps.sh
source .venv/bin/activate
mkdir -p runs/atari_exps/gate4 runs/atari_exps/gate4_bandit_refresh runs/atari_wms/pong_fracs logs reports/gate4

read -ra GPU_LIST <<< "${GPUS:-0 1}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }
MAX_JOBS=$(( ${#GPU_LIST[@]} * 2 ))
SLOT_PIDS=()

USE_WM_V2="${USE_WM_V2:-0}"
STAGES="${STAGES:-all}"
HARD_BATCH_M="${HARD_BATCH_M:-16}"
EXP3_PONG_STEPS="${EXP3_PONG_STEPS:-450000}"
EXP3_BREAKOUT_STEPS="${EXP3_BREAKOUT_STEPS:-250000}"

WM_PONG="${WM_PONG:-runs/atari_wms/pong/world_model.pt}"
WM_BOWLING="${WM_BOWLING:-runs/atari_wms/bowling/world_model.pt}"
if [ "$USE_WM_V2" = "1" ]; then
  WM_SI="${WM_SI:-runs/atari_wms/space_invaders_v2/world_model.pt}"
  WM_SG="${WM_SG:-runs/atari_wms/star_gunner_v2/world_model.pt}"
  WM_BREAKOUT="${WM_BREAKOUT:-runs/atari_wms/breakout_v2/world_model.pt}"
else
  WM_SI="${WM_SI:-runs/atari_wms/space_invaders/world_model.pt}"
  WM_SG="${WM_SG:-runs/atari_wms/star_gunner/world_model.pt}"
  WM_BREAKOUT="${WM_BREAKOUT:-runs/atari_wms/breakout/world_model.pt}"
fi

should_run() {
  local target="$1"
  [ "$STAGES" = "all" ] && return 0
  case " $STAGES " in
    *" $target "*) return 0 ;;
    *) return 1 ;;
  esac
}

echo "Gate 4 config: GPUS='${GPUS:-0 1}' USE_WM_V2=$USE_WM_V2 STAGES='$STAGES' HARD_BATCH_M=$HARD_BATCH_M EXP3_PONG_STEPS=$EXP3_PONG_STEPS EXP3_BREAKOUT_STEPS=$EXP3_BREAKOUT_STEPS"
echo "  WM_PONG=$WM_PONG | WM_SI=$WM_SI | WM_SG=$WM_SG | WM_BREAKOUT=$WM_BREAKOUT"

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

# 0) Gate 2 SW-UCB Consistency Refresh (exp1a & exp1b, W=50 & W=500, 3 seeds)
if should_run exp1_bandit_refresh; then
  for EXP in exp1a exp1b; do
    for SEED in 0 1 2; do
      for BW in 50 500; do
        TAG="sliding_bandit"
        [ "$BW" != "50" ] && TAG="sliding_bandit_W${BW}"
        OUT="runs/atari_exps/gate4_bandit_refresh/${EXP}_${TAG}_L60_s${SEED}.json"
        if [ -f "$OUT" ]; then continue; fi
        wait_for_slot
        GPU=$(gpu_for "$FREE_SLOT")
        CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
          --experiment "$EXP" --selector sliding_bandit --bandit-window "$BW" \
          --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" --episodes 20 \
          --q-opt runs/atari_sources/pong/q_best.pt \
          --q-partial runs/atari_sources/pong/q_partial.pt \
          --q-other runs/atari_sources/bowling/q_best.pt \
          --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
          --h-target "$WM_PONG" \
          --h-other "$WM_BOWLING" \
          --out-path "$OUT" \
          > "logs/g4_refresh_${EXP}_${TAG}_s${SEED}.log" 2>&1 &
        SLOT_PIDS[$FREE_SLOT]=$!
      done
    done
  done
  drain_slots
fi

# 1) Exp 2A: Cross-game switching (2 full cycles: P -> SI -> SG -> P -> SI -> SG)
if should_run exp2a; then
  for SEED in 0 1 2; do
    for SEL in naive_td model_only sliding_bandit value_error value_aware_lcb; do
      OUT="runs/atari_exps/gate4/exp2a_${SEL}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2a --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed "$SEED" \
        --episodes 60 --switch-every 10 \
        --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
        --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
        --switch-hs "$WM_PONG" "$WM_SI" "$WM_SG" \
        --out-path "$OUT" \
        > "logs/g4_exp2a_${SEL}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done
    # Fair longer-window SW-UCB baseline (W=500) for sparse-reward Pong
    OUT="runs/atari_exps/gate4/exp2a_sliding_bandit_W500_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2a --selector sliding_bandit --bandit-window 500 --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed "$SEED" \
        --episodes 60 --switch-every 10 \
        --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
        --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
        --switch-hs "$WM_PONG" "$WM_SI" "$WM_SG" \
        --out-path "$OUT" \
        > "logs/g4_exp2a_sliding_bandit_W500_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  done
  drain_slots
fi

# 2) Exp 2A-Hard: 6 candidates (Opt + Partial per game, 2 full cycles)
if should_run exp2a_hard; then
  for SEED in 0 1 2; do
    for SEL in model_only value_error value_aware_lcb; do
      OUT="runs/atari_exps/gate4/exp2a_hard_${SEL}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2a_hard --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M "$HARD_BATCH_M" --select-every-k 8 --seed "$SEED" \
        --episodes 60 --switch-every 10 \
        --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
        --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
        --switch-partial-qs runs/atari_sources/pong/q_partial.pt runs/atari_sources/space_invaders/q_partial.pt runs/atari_sources/star_gunner/q_partial.pt \
        --switch-hs "$WM_PONG" "$WM_SI" "$WM_SG" \
        --out-path "$OUT" \
        > "logs/g4_exp2a_hard_${SEL}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done
    OUT="runs/atari_exps/gate4/exp2a_hard_sliding_bandit_W500_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2a_hard --selector sliding_bandit --bandit-window 500 --horizon-L 60 --w-M 6.0 --batch-M "$HARD_BATCH_M" --select-every-k 8 --seed "$SEED" \
        --episodes 60 --switch-every 10 \
        --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
        --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
        --switch-partial-qs runs/atari_sources/pong/q_partial.pt runs/atari_sources/space_invaders/q_partial.pt runs/atari_sources/star_gunner/q_partial.pt \
        --switch-hs "$WM_PONG" "$WM_SI" "$WM_SG" \
        --out-path "$OUT" \
        > "logs/g4_exp2a_hard_sliding_bandit_W500_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  done
  drain_slots
fi

# 3) Exp 2B: Same-visuals Pong UP<->DOWN swap (2 full cycles: 40 eps, switch every 10)
if should_run exp2b; then
  for SEED in 0 1 2; do
    for SEL in model_only sliding_bandit value_error value_aware_lcb; do
      OUT="runs/atari_exps/gate4/exp2b_${SEL}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2b --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed "$SEED" \
        --episodes 40 --switch-every 10 \
        --target-env PongNoFrameskip-v4 \
        --q-opt runs/atari_sources/pong/q_best.pt \
        --h-target "$WM_PONG" \
        --out-path "$OUT" \
        > "logs/g4_exp2b_${SEL}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done
    OUT="runs/atari_exps/gate4/exp2b_sliding_bandit_W500_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2b --selector sliding_bandit --bandit-window 500 --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed "$SEED" \
        --episodes 40 --switch-every 10 \
        --target-env PongNoFrameskip-v4 \
        --q-opt runs/atari_sources/pong/q_best.pt \
        --h-target "$WM_PONG" \
        --out-path "$OUT" \
        > "logs/g4_exp2b_sliding_bandit_W500_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  done
  drain_slots
fi

# 4) Exp 3: Online Bootstrapping on Pong (shared + online H0) and Breakout (~250k steps)
if should_run exp3; then
  EXP3_COMMON=(
    --experiment exp3 --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 16
    --episodes 1000
    --exp3-eps-start 0.15 --exp3-eps-end 0.02 --exp3-eps-decay-steps 100000
  )
  for SEED in 0 1 2; do
    # 4a) Pong with shared pre-trained H_pong
    for SPEC in "fixed:0:fixed0" "fixed:1:fixed1" "naive_td:0:naive_td" "value_error:0:value_error" "value_aware_lcb:0:value_aware_lcb"; do
      IFS=: read -r SEL FIDX TAG <<< "$SPEC"
      OUT="runs/atari_exps/gate4/exp3_pong_${TAG}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        "${EXP3_COMMON[@]}" --max-steps "$EXP3_PONG_STEPS" --selector "$SEL" --fixed-index "$FIDX" --seed "$SEED" \
        --target-env PongNoFrameskip-v4 \
        --q-partial runs/atari_sources/pong/q_partial.pt \
        --h-target "$WM_PONG" \
        --out-path "$OUT" \
        > "logs/g4_exp3_pong_${TAG}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done

    # 4b) Pong with online-learned H_0 (decorrelated replay minibatch updates)
    for SEL in value_error value_aware_lcb; do
      OUT="runs/atari_exps/gate4/exp3_pong_onlineH0_${SEL}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        "${EXP3_COMMON[@]}" --max-steps "$EXP3_PONG_STEPS" --selector "$SEL" --online-h0 --seed "$SEED" \
        --target-env PongNoFrameskip-v4 \
        --q-partial runs/atari_sources/pong/q_partial.pt \
        --h-target "$WM_PONG" \
        --out-path "$OUT" \
        > "logs/g4_exp3_pong_onlineH0_${SEL}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done

    # 4c) Breakout with shared WM_BREAKOUT
    for SPEC in "fixed:0:fixed0" "fixed:1:fixed1" "value_error:0:value_error" "value_aware_lcb:0:value_aware_lcb"; do
      IFS=: read -r SEL FIDX TAG <<< "$SPEC"
      OUT="runs/atari_exps/gate4/exp3_breakout_${TAG}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot
      GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        "${EXP3_COMMON[@]}" --max-steps "$EXP3_BREAKOUT_STEPS" --selector "$SEL" --fixed-index "$FIDX" --seed "$SEED" \
        --target-env BreakoutNoFrameskip-v4 \
        --q-partial runs/atari_sources/breakout/q_partial.pt \
        --h-target "$WM_BREAKOUT" \
        --out-path "$OUT" \
        > "logs/g4_exp3_breakout_${TAG}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done
  done
  drain_slots
fi

# 5) Exp 4: Model-Imperfection Robustness Curve (Pong WMs on 5%, 15%, 30%, 60% data)
if should_run exp4; then
  # Train degraded Pong world models in parallel across available GPUs
  FRAC_IDX=0
  for FRAC in 0.05 0.15 0.30 0.60; do
    if [ ! -f "runs/atari_wms/pong_fracs/f_${FRAC}/world_model.pt" ]; then
      wait_for_slot
      GPU=$(gpu_for "$FRAC_IDX")
      FRAC_IDX=$(( FRAC_IDX + 1 ))
      CUDA_VISIBLE_DEVICES=$GPU python scripts/03_train_world_model.py \
        --replay runs/atari_sources/pong/replay.npz \
        --out-dir "runs/atari_wms/pong_fracs/f_${FRAC}" \
        --name "H_pong_${FRAC}" --data-fraction "$FRAC" --total-steps 30000 \
        --amp-mode auto --diagnostic-horizon 40 \
        > "logs/g4_wm_frac_${FRAC}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  done
  drain_slots

  for FRAC in 0.05 0.15 0.30 0.60; do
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
          --h-other "$WM_BOWLING" \
          --out-path "$OUT" \
          > "logs/g4_exp4_${FRAC}_${SEL}_s${SEED}.log" 2>&1 &
        SLOT_PIDS[$FREE_SLOT]=$!
      done
    done
  done
  drain_slots
fi

python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate4
echo "Gate 4 complete! Copy reports/gate4/ back to your laptop."
