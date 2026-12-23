#!/usr/bin/env bash
set -euo pipefail

# GATE 5 DEFENSE EXTRAS (UTIA):
# Closes every remaining opponent objection on Atari (Straka, Novotny, Pevny):
#   probe     : ~30s zero-shot ALE mode/difficulty transfer probe (scripts/07_probe_ale_difficulties.py)
#   bpr       : Bayesian Policy Reuse (Rosman 2016) on exp1b, exp2a, exp2a_hard, exp2b (3 seeds)
#   two_stage : Two-Stage O(N + K*L) pre-filtered LCB (Novotny Q6 / Straka #10) on exp2a_hard (3 seeds)
#   jsrl      : Jump-Start RL (Uchendu 2023) on exp3 Pong (800k) & Breakout (500k) (3 seeds)
#   exp5      : Cross-difficulty transfer with NO Q* in library (Novotny #5 + Pevny Ref [19])
#   seeds5    : Optional extra seeds 3 & 4 for exp1b (L=60) and exp2b (matches Novotny ">=5 seeds")
#
# Usage:
#   GPUS="0 1" STAGES="probe bpr two_stage jsrl exp5" bash scripts/utia_stage5_defense_extras.sh
source .venv/bin/activate
mkdir -p runs/atari_exps/gate5_defense runs/atari_exps/gate5_seeds5 runs/atari_exps/gate4_exp3_overtake logs reports/gate5_defense

read -ra GPU_LIST <<< "${GPUS:-0 1}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }
MAX_JOBS=$(( ${#GPU_LIST[@]} * 2 ))
SLOT_PIDS=()

STAGES="${STAGES:-probe bpr two_stage jsrl exp5}"
USE_WM_V2="${USE_WM_V2:-1}"
WM_PONG="${WM_PONG:-runs/atari_wms/pong/world_model.pt}"
WM_BOWLING="${WM_BOWLING:-runs/atari_wms/bowling/world_model.pt}"
if [ "$USE_WM_V2" = "1" ]; then
  WM_SI="${WM_SI:-runs/atari_wms/space_invaders_v2/world_model.pt}"
  WM_SG="${WM_SG:-runs/atari_wms/star_gunner_v2_a5000/world_model.pt}"
else
  WM_SI="${WM_SI:-runs/atari_wms/space_invaders/world_model.pt}"
  WM_SG="${WM_SG:-runs/atari_wms/star_gunner/world_model.pt}"
fi
WM_BREAKOUT="${WM_BREAKOUT:-runs/atari_wms/breakout/world_model.pt}"

EXP5_ENV="${EXP5_ENV:-PongNoFrameskip-v4}"
EXP5_MODE="${EXP5_MODE:-0}"
EXP5_DIFF="${EXP5_DIFF:-2}"
EXP5_STEPS="${EXP5_STEPS:-800000}"

should_run() {
  local target="$1"
  [ "$STAGES" = "all" ] && return 0
  case " $STAGES " in
    *" $target "*) return 0 ;;
    *) return 1 ;;
  esac
}

echo "Gate 5 Defense config: GPUS='${GPUS:-0 1}' STAGES='$STAGES' EXP5='${EXP5_ENV}(m=${EXP5_MODE},d=${EXP5_DIFF},${EXP5_STEPS})'"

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

# 1) Fast ~30s ALE mode/difficulty zero-shot probe
if should_run probe; then
  CUDA_VISIBLE_DEVICES=$(gpu_for 0) python scripts/07_probe_ale_difficulties.py --episodes 5 --out-dir reports/gate5_defense
fi

# 2) BPR baseline (Rosman 2016) across exp1b, exp2a, exp2a_hard, exp2b (3 seeds, super fast!)
if should_run bpr; then
  for SEED in 0 1 2; do
    OUT="runs/atari_exps/gate5_defense/exp1b_bpr_L60_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp1b --selector bpr --bandit-window 500 --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" --episodes 20 \
        --q-opt runs/atari_sources/pong/q_best.pt --q-partial runs/atari_sources/pong/q_partial.pt \
        --q-other runs/atari_sources/bowling/q_best.pt --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
        --h-target "$WM_PONG" --h-other "$WM_BOWLING" --out-path "$OUT" > "logs/g5_exp1b_bpr_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
    OUT="runs/atari_exps/gate5_defense/exp2a_bpr_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2a --selector bpr --bandit-window 500 --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed "$SEED" \
        --episodes 60 --switch-every 10 \
        --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
        --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
        --switch-hs "$WM_PONG" "$WM_SI" "$WM_SG" --out-path "$OUT" > "logs/g5_exp2a_bpr_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
    OUT="runs/atari_exps/gate5_defense/exp2a_hard_bpr_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2a_hard --selector bpr --bandit-window 500 --horizon-L 60 --w-M 6.0 --batch-M 16 --select-every-k 8 --seed "$SEED" \
        --episodes 60 --switch-every 10 \
        --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
        --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
        --switch-partial-qs runs/atari_sources/pong/q_partial.pt runs/atari_sources/space_invaders/q_partial.pt runs/atari_sources/star_gunner/q_partial.pt \
        --switch-hs "$WM_PONG" "$WM_SI" "$WM_SG" --out-path "$OUT" > "logs/g5_exp2a_hard_bpr_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
    OUT="runs/atari_exps/gate5_defense/exp2b_bpr_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2b --selector bpr --bandit-window 500 --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed "$SEED" \
        --episodes 40 --switch-every 10 --target-env PongNoFrameskip-v4 \
        --q-opt runs/atari_sources/pong/q_best.pt --h-target "$WM_PONG" --out-path "$OUT" > "logs/g5_exp2b_bpr_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  done
  drain_slots
fi

# 3) Two-Stage O(N + K*L) Pre-Filtered LCB on exp2a_hard (Novotny Q6 / Straka #10)
if should_run two_stage; then
  for SEED in 0 1 2; do
    OUT="runs/atari_exps/gate5_defense/exp2a_hard_two_stage_lcb_s${SEED}.json"
    if [ -f "$OUT" ]; then continue; fi
    wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      --experiment exp2a_hard --selector two_stage_lcb --top-k-filter 2 --horizon-L 60 --w-M 6.0 --batch-M 16 --select-every-k 8 --seed "$SEED" \
      --episodes 60 --switch-every 10 \
      --switch-envs PongNoFrameskip-v4 SpaceInvadersNoFrameskip-v4 StarGunnerNoFrameskip-v4 \
      --switch-qs runs/atari_sources/pong/q_best.pt runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt \
      --switch-partial-qs runs/atari_sources/pong/q_partial.pt runs/atari_sources/space_invaders/q_partial.pt runs/atari_sources/star_gunner/q_partial.pt \
      --switch-hs "$WM_PONG" "$WM_SI" "$WM_SG" --out-path "$OUT" > "logs/g5_exp2a_hard_two_stage_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  done
  drain_slots
fi

# 4) JSRL baseline (Uchendu 2023) directly comparable to exp3 overtake suite
if should_run jsrl; then
  for SEED in 0 1 2; do
    OUT="runs/atari_exps/gate4_exp3_overtake/exp3_pong_jsrl_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp3 --selector jsrl --jsrl-init-horizon 600 --jsrl-horizon-step 60 --jsrl-eval-episodes 10 \
        --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 16 --seed "$SEED" --episodes 5000 --max-steps 800000 \
        --q0-buffer-capacity 500000 --q0-train-freq 2 --q0-lr 1.5e-4 --q0-eval-every 25000 \
        --exp3-eps-start 0.15 --exp3-eps-end 0.02 --exp3-eps-decay-steps 100000 \
        --target-env PongNoFrameskip-v4 --q-partial runs/atari_sources/pong/q_partial.pt --h-target "$WM_PONG" \
        --out-path "$OUT" > "logs/g5_exp3_pong_jsrl_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
    OUT="runs/atari_exps/gate4_exp3_overtake/exp3_breakout_jsrl_s${SEED}.json"
    if [ ! -f "$OUT" ]; then
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp3 --selector jsrl --jsrl-init-horizon 250 --jsrl-horizon-step 25 --jsrl-eval-episodes 10 \
        --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 16 --seed "$SEED" --episodes 5000 --max-steps 500000 \
        --q0-buffer-capacity 500000 --q0-train-freq 2 --q0-lr 1.5e-4 --q0-eval-every 25000 \
        --exp3-eps-start 0.15 --exp3-eps-end 0.02 --exp3-eps-decay-steps 100000 \
        --target-env BreakoutNoFrameskip-v4 --q-partial runs/atari_sources/breakout/q_partial.pt --h-target "$WM_BREAKOUT" \
        --out-path "$OUT" > "logs/g5_exp3_breakout_jsrl_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    fi
  done
  drain_slots
fi

# 5) Exp 5: Cross-difficulty transfer with NO Q* in library (easy -> hard ALE difficulty/mode)
if should_run exp5; then
  if [[ "$EXP5_ENV" == *"Breakout"* ]]; then
    SRC_QS=(runs/atari_sources/breakout/q_best.pt runs/atari_sources/pong/q_best.pt runs/atari_sources/bowling/q_best.pt)
    SRC_HS=("$WM_BREAKOUT" "$WM_PONG" "$WM_BOWLING")
  elif [[ "$EXP5_ENV" == *"SpaceInvaders"* ]]; then
    SRC_QS=(runs/atari_sources/space_invaders/q_best.pt runs/atari_sources/star_gunner/q_best.pt runs/atari_sources/pong/q_best.pt)
    SRC_HS=("$WM_SI" "$WM_SG" "$WM_PONG")
  else
    SRC_QS=(runs/atari_sources/pong/q_best.pt runs/atari_sources/bowling/q_best.pt runs/atari_sources/space_invaders/q_best.pt)
    SRC_HS=("$WM_PONG" "$WM_BOWLING" "$WM_SI")
  fi

  for SEED in 0 1 2; do
    # 5a) Zero-shot cross-task selection (NO optimal policy in library!)
    for SEL in naive_td model_only bpr value_error value_aware_lcb two_stage_lcb; do
      OUT="runs/atari_exps/gate5_defense/exp5_zs_${SEL}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp5 --selector "$SEL" --top-k-filter 2 --bandit-window 500 \
        --target-env "$EXP5_ENV" --env-mode "$EXP5_MODE" --env-difficulty "$EXP5_DIFF" \
        --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed "$SEED" --episodes 20 \
        --switch-qs "${SRC_QS[@]}" --switch-hs "${SRC_HS[@]}" \
        --out-path "$OUT" > "logs/g5_exp5_zs_${SEL}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done

    # 5b) Cross-difficulty bootstrapping & overtaking with online Q_Scratch + multi-step H_0
    for SPEC in "fixed:0:fixed_rel:150000:" "fixed:3:fixed_scratch:${EXP5_STEPS}:" "jsrl:0:jsrl:${EXP5_STEPS}:" "value_aware_lcb:0:onlineH0_lcb:${EXP5_STEPS}:--online-h0 --h0-multistep" "two_stage_lcb:0:onlineH0_two_stage:${EXP5_STEPS}:--online-h0 --h0-multistep --top-k-filter 2"; do
      IFS=: read -r SEL FIDX TAG MAXS EXTRA <<< "$SPEC"
      OUT="runs/atari_exps/gate5_defense/exp5_boot_${TAG}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      # shellcheck disable=SC2086
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp5 --exp5-with-scratch --selector "$SEL" --fixed-index "$FIDX" \
        --jsrl-init-horizon 400 --jsrl-horizon-step 40 --jsrl-eval-episodes 10 \
        --target-env "$EXP5_ENV" --env-mode "$EXP5_MODE" --env-difficulty "$EXP5_DIFF" \
        --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 16 --seed "$SEED" \
        --episodes 5000 --max-steps "$MAXS" \
        --q0-buffer-capacity 500000 --q0-train-freq 2 --q0-lr 1.5e-4 --q0-eval-every 25000 \
        --exp3-eps-start 0.15 --exp3-eps-end 0.02 --exp3-eps-decay-steps 100000 \
        --switch-qs "${SRC_QS[@]}" --switch-hs "${SRC_HS[@]}" $EXTRA \
        --out-path "$OUT" > "logs/g5_exp5_boot_${TAG}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done
  done
  drain_slots
fi

# 6) Optional extra seeds (3, 4) for exp1b & exp2b -> 5 total seeds matching Novotny
if should_run seeds5; then
  for SEED in 3 4; do
    for SEL in naive_td model_only sliding_bandit value_error model_return value_aware_lcb; do
      OUT="runs/atari_exps/gate5_seeds5/exp1b_${SEL}_L60_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp1b --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" --episodes 20 \
        --q-opt runs/atari_sources/pong/q_best.pt --q-partial runs/atari_sources/pong/q_partial.pt \
        --q-other runs/atari_sources/bowling/q_best.pt --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
        --h-target "$WM_PONG" --h-other "$WM_BOWLING" --out-path "$OUT" > "logs/g5_exp1b_${SEL}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done
    for SEL in model_only sliding_bandit value_error value_aware_lcb; do
      OUT="runs/atari_exps/gate5_seeds5/exp2b_${SEL}_s${SEED}.json"
      if [ -f "$OUT" ]; then continue; fi
      wait_for_slot; GPU=$(gpu_for "$FREE_SLOT")
      CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
        --experiment exp2b --selector "$SEL" --horizon-L 60 --w-M 6.0 --batch-M 8 --select-every-k 8 --seed "$SEED" \
        --episodes 40 --switch-every 10 --target-env PongNoFrameskip-v4 \
        --q-opt runs/atari_sources/pong/q_best.pt --h-target "$WM_PONG" --out-path "$OUT" > "logs/g5_exp2b_${SEL}_s${SEED}.log" 2>&1 &
      SLOT_PIDS[$FREE_SLOT]=$!
    done
  done
  drain_slots
fi

python scripts/06_analyze_runs.py --runs-dir runs/atari_exps/gate5_defense --out-dir reports/gate5_defense
echo "Gate 5 Defense Extras complete! Inspect reports/gate5_defense/report.md."
