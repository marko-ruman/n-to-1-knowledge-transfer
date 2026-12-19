#!/usr/bin/env bash
set -euo pipefail

# GATE 2B (UTIA):
#   1) Extend exp1b value_aware_lcb horizon sweep to L in {80, 100} (3 seeds, 15 eps each).
#   2) Automatically select BEST_L (highest mean oracle accuracy across seeds for exp1b
#      value_aware_lcb over all completed Gate 2 + Gate 2B runs).
#   3) Run apples-to-apples comparisons at BEST_L (3 seeds, 15 eps each):
#        - exp1a: value_aware_lcb, value_error, model_return
#        - exp1b: value_error, model_return (and value_aware_lcb only if missing)
#   4) Generate reports/gate2b/ (full combined view across all runs).
#
# Usage: GPUS="0 1" bash scripts/utia_stage2b_high_L.sh   (or GPUS="0")
source .venv/bin/activate
mkdir -p runs/atari_exps/gate2b logs reports/gate2b

read -ra GPU_LIST <<< "${GPUS:-0}"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }
MAX_JOBS=$(( ${#GPU_LIST[@]} * 2 ))
SLOT_PIDS=()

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

# 1) High-L sweep: L in {80, 100} on exp1b value_aware_lcb (3 seeds)
for SEED in 0 1 2; do
  for L in 80 100; do
    OUT="runs/atari_exps/gate2b/exp1b_lcb_L${L}_s${SEED}.json"
    if [ -f "$OUT" ]; then continue; fi
    wait_for_slot
    GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      --experiment exp1b --selector value_aware_lcb --horizon-L "$L" \
      --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" --episodes 15 \
      --q-opt runs/atari_sources/pong/q_best.pt \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --q-other runs/atari_sources/bowling/q_best.pt \
      --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
      --h-target runs/atari_wms/pong/world_model.pt \
      --h-other runs/atari_wms/bowling/world_model.pt \
      --out-path "$OUT" \
      > "logs/g2b_exp1b_lcb_L${L}_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  done
done
drain_slots

# 2) Automatically pick BEST_L from completed exp1b value_aware_lcb runs (Gate 2 + 2B)
BEST_L=$(python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

by_L = defaultdict(list)
for d in (Path("runs/atari_exps/gate2"), Path("runs/atari_exps/gate2b")):
    if not d.exists():
        continue
    for p in sorted(d.glob("*.json")):
        if p.name.endswith("_meta.json"):
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        args = payload.get("args", {})
        res = payload.get("results", {})
        if args.get("experiment") != "exp1b":
            continue
        if args.get("selector") != "value_aware_lcb":
            continue
        if args.get("decoupled", False):
            continue
        accs = res.get("oracle_accs", [])
        if accs:
            by_L[int(args["horizon_L"])].append(float(np.mean(accs)))

if not by_L:
    print(60)
else:
    # Require >= 2 runs when possible; break ties toward smaller (faster) L
    ranked = sorted(
        by_L.items(),
        key=lambda kv: (len(kv[1]) >= 2, round(float(np.mean(kv[1])), 6), -kv[0]),
        reverse=True,
    )
    print(ranked[0][0])
PY
)
echo ">>> Selected BEST_L=${BEST_L} for apples-to-apples comparisons (logged to reports/gate2b/best_L.txt)"
echo "${BEST_L}" > reports/gate2b/best_L.txt

# 3) Apples-to-apples comparison at BEST_L across exp1a & exp1b (3 seeds, 15 eps)
#    (If BEST_L == 20, Gate 2 already has these; skip guards handle it automatically.)
for SEED in 0 1 2; do
  # exp1a: value_aware_lcb, value_error, model_return
  for SEL in value_aware_lcb value_error model_return; do
    OUT="runs/atari_exps/gate2b/exp1a_${SEL}_L${BEST_L}_s${SEED}.json"
    GATE2_EXISTING="runs/atari_exps/gate2/exp1a_${SEL}_L${BEST_L}_s${SEED}.json"
    if [ -f "$OUT" ] || [ -f "$GATE2_EXISTING" ]; then continue; fi
    wait_for_slot
    GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      --experiment exp1a --selector "$SEL" --horizon-L "$BEST_L" \
      --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" --episodes 15 \
      --q-opt runs/atari_sources/pong/q_best.pt \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --q-other runs/atari_sources/bowling/q_best.pt \
      --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
      --h-target runs/atari_wms/pong/world_model.pt \
      --h-other runs/atari_wms/bowling/world_model.pt \
      --out-path "$OUT" \
      > "logs/g2b_exp1a_${SEL}_L${BEST_L}_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  done

  # exp1b: value_error, model_return (value_aware_lcb already exists from Gate 2 / step 1)
  for SEL in value_error model_return; do
    OUT="runs/atari_exps/gate2b/exp1b_${SEL}_L${BEST_L}_s${SEED}.json"
    GATE2_EXISTING="runs/atari_exps/gate2/exp1b_${SEL}_L${BEST_L}_s${SEED}.json"
    if [ -f "$OUT" ] || [ -f "$GATE2_EXISTING" ]; then continue; fi
    wait_for_slot
    GPU=$(gpu_for "$FREE_SLOT")
    CUDA_VISIBLE_DEVICES=$GPU python scripts/05_run_atari_experiment.py \
      --experiment exp1b --selector "$SEL" --horizon-L "$BEST_L" \
      --w-M 6.0 --batch-M 8 --select-every-k 4 --seed "$SEED" --episodes 15 \
      --q-opt runs/atari_sources/pong/q_best.pt \
      --q-partial runs/atari_sources/pong/q_partial.pt \
      --q-other runs/atari_sources/bowling/q_best.pt \
      --q-bad-cons runs/atari_sources/pong/q_bad_consistent.pt \
      --h-target runs/atari_wms/pong/world_model.pt \
      --h-other runs/atari_wms/bowling/world_model.pt \
      --out-path "$OUT" \
      > "logs/g2b_exp1b_${SEL}_L${BEST_L}_s${SEED}.log" 2>&1 &
    SLOT_PIDS[$FREE_SLOT]=$!
  done
done
drain_slots

python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/gate2b
echo "Gate 2B complete! BEST_L=${BEST_L}. Inspect reports/gate2b/report.md (then update Gate 4 --horizon-L if desired)."
