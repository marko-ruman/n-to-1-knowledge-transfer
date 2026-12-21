# Experiments, Hypotheses & UTIA Command Reference

Central lab notebook and copy-paste command sheet for the N-to-1 Knowledge Transfer project.

---

## 1. Current Verified Results Snapshot

### Gate 1 & Gate 3 — Source Policies & World Models (UTIA)
- **Double-DQN Sources (`CleanRL + 3-step TD`, `full_action_space=True`, 18 actions):**
  - `atari_sources/pong` (2M): Best Raw **`20.20`**, Final Raw `19.00`, `q_partial.pt` at `+7.2`.
  - `atari_sources/bowling` (2M): Best Raw **`65.50`**, Final Raw `14.40` (`q_best.pt` used).
  - `atari_sources/breakout` (3M + 50k `ε=0.35` explore replay): Best Raw **`146.70`**, Final Raw `112.00` (Clip `42.10`).
  - `atari_sources/space_invaders` (3M + 50k `ε=0.35` explore replay): Best Raw **`1014.50`**, Final Raw `795.00` (Clip `43.90`).
  - `atari_sources/star_gunner` (3M + 50k `ε=0.35` explore replay): Best Raw **`31590.00`**, Final Raw `21210.00` (Clip `93.60`).
  - `atari_sources/pong/q_bad_consistent.pt` (on-policy `NOOP` FQE + detached `q_pi` margin): `final_td_loss = 0.0123`, `mean_q_pi = -1.384`.
- **World Models v1 (`reports/gate3/`):**
  - `atari_wms/bowling` (`c=32`, 60k): Step-1 **`47.96 dB`** → Step-20 **`42.22 dB`** → Step-40 **`39.25 dB`**, Rew MAE **`0.0014`**.
  - `atari_wms/pong` (`c=32`, 60k): Step-1 **`44.65 dB`** → Step-20 **`37.67 dB`** → Step-40 **`35.53 dB`**, Rew MAE **`0.0053`**.
  - `atari_wms/breakout` (`c=48`, 80k): Step-1 **`47.64 dB`** → Step-20 `34.45 dB` → Step-40 `30.28 dB`, Rew MAE `0.0752` *(ball vanishes on wall bounce at step 10)*.
  - `atari_wms/space_invaders` (`c=48`, 80k): Step-1 `38.19 dB` → Step-20 `33.48 dB` → Step-40 `32.68 dB`, Rew MAE `0.0631` *(thin lasers fade by step 10–20)*.
  - `atari_wms/star_gunner` (`c=48`, 80k): Step-1 `36.53 dB` → Step-20 `31.21 dB` → Step-40 `30.51 dB`, Rew MAE `0.0618` *(UFO ghosting + bullet erasure)*.
- **World Models v2 (IN PROGRESS on `kasuar` + `lachtan`):**
  - CoordConv + 4-head bottleneck self-attention + post-decoder multi-scale reward/done head + Bayes logit calibration (`-log(w)`) + foreground/sprite contrast weighting (`fg_w=8.0, motion_w=20.0, static_clip=0.0, beta=0.005`) + chunked live BPTT (`bptt_chunk=4`) + auto `bf16` (Ampere+) / `fp16+GradScaler` (Turing `kasuar`).
  - `kasuar`: `breakout_v2` & `space_invaders_v2`. `lachtan` GPU 0: `star_gunner_v2_a5000`.

### Gate 2B — Extended Horizon Sweep & Fair Baselines (`exp1b`, 3 seeds each, `w_M=6.0`, `batch_M=8`)
- `exp1b` `value_aware_lcb`: `L=1: 0.013`, `L=5: 0.090`, `L=10: 0.299`, `L=20: 0.769 (+12.12)`, `L=40: 0.886 (+13.27)`, **`L=60: 0.905 [0.889, 0.912] (+16.89)`**, `L=80: 0.881 (+17.62)`, `L=100: 0.886 (+18.38)`.
- `exp1b` at `BEST_L=60`: `value_error: 0.122 (-19.71)`, `model_return: 0.000 (+8.29)`.
- `exp1a` at `BEST_L=60`: `value_aware_lcb: 0.897 [0.871, 0.912] (+16.71)` vs `value_error: 0.252 (-16.87)` vs `model_return: 0.976 (+19.40)`.

### Gate 4A Pilot (completed partial snapshot, `L=60`, `k=8`, `s0`)
- `exp2b` (`Pong` UP↔DOWN swap, 20 eps): `model_only`, `value_error`, and `value_aware_lcb` all hit **`T0=0.997 (+19.2)` / `T1=0.994 (+18.5)`**; fixed global SW-UCB (`W=50`) hits `0.504 (-15.3)` / `0.498 (-16.2)` due to sparse Pong rewards.
- `exp2a` (`P → SI → SG`, 30 eps): `model_only` `0.994` (`P=1.000, SI=0.998, SG=0.984`); `naive_td` `0.923`; `value_aware_lcb` (in progress `22/30`) leads `value_error` (`24/30`) on `SI` (`0.984 vs 0.902`) and `SG` (`0.974 vs 0.818`). `exp2a_hard` runs next on `lachtan` GPU 1.

### Gate 2 — Pong Exp 1A/1B & Horizon Sweep (54 / 54 complete, `w_M=6.0`, `batch_M=8`)
| Exp | Selector | `L` | Seeds | Raw Return IQM [95% CI] | Accuracy IQM [95% CI] |
|---|---|---:|---:|---:|---:|
| `exp1a` | `naive_td` | 20 | 3 | `-20.98 [-21.00, -20.95]` | `0.029 [0.012, 0.049]` |
| `exp1a` | `value_error` | 20 | 3 | `-15.80 [-20.10, -12.85]` | `0.271 [0.223, 0.301]` |
| `exp1a` | `model_only` | 20 | 3 | `-11.38 [-11.60, -11.00]` | `0.331 [0.331, 0.331]` |
| `exp1a` | `model_return` | 20 | 3 | **`19.15 [19.10, 19.25]`** | **`0.990 [0.988, 0.992]`** |
| `exp1a` | `sliding_bandit` | 20 | 3 | `16.32 [14.50, 18.30]` | `0.731 [0.487, 0.948]` |
| `exp1a` | `value_aware_lcb` | 20 | 3 | `11.57 [7.95, 15.20]` | `0.766 [0.732, 0.802]` |
| `exp1b` | `naive_td` | 20 | 3 | `-20.98 [-21.00, -20.95]` | `0.030 [0.012, 0.049]` |
| `exp1b` | `value_error` | 20 | 3 | `-19.62 [-20.45, -18.40]` | `0.174 [0.140, 0.196]` |
| `exp1b` | `model_only` | 20 | 3 | `-13.18 [-13.75, -12.65]` | `0.203 [0.201, 0.205]` |
| `exp1b` | `model_return` | 20 | 3 | `7.97 [6.45, 9.45]` | **`0.000 [0.000, 0.000]`** |
| `exp1b` | `sliding_bandit` | 20 | 3 | `11.88 [5.45, 18.00]` | `0.443 [0.005, 0.876]` |
| `exp1b` | `value_aware_lcb` | 1 | 3 | `-21.00 [-21.00, -21.00]` | `0.013 [0.011, 0.017]` |
| `exp1b` | `value_aware_lcb` | 5 | 3 | `-20.89 [-21.00, -20.80]` | `0.090 [0.070, 0.107]` |
| `exp1b` | `value_aware_lcb` | 10 | 3 | `-20.44 [-20.60, -20.20]` | `0.299 [0.242, 0.341]` |
| `exp1b` | `value_aware_lcb` | 20 | 6 | `12.12 [7.89, 14.90]` | `0.769 [0.729, 0.797]` |
| `exp1b` | `value_aware_lcb` | 40 | 3 | `13.27 [12.53, 14.47]` | `0.886 [0.877, 0.900]` |
| `exp1b` | `value_aware_lcb` | 60 | 3 | **`16.89 [15.53, 18.33]`** | **`0.905 [0.889, 0.912]`** |

---

## 2. Hypotheses & Future Experiments Backlog

1. **H1 — Horizon Scaling Peak (`L = 80, 100`, tested in Gate 2B):**
   - Does `value_aware_lcb` continue improving past `L = 60` (`0.905`), or does compounding world-model drift cause a plateau/U-turn between `L = 60` and `L = 100`?
   - Also check whether `value_error` and `model_return` still fail at `BEST_L` (apples-to-apples fairness).

2. **H2 — Score EMA Smoothing (cheap test for `0.905 → 0.95+` without retraining WMs):**
   - Currently selection is memoryless every `select_every_k = 4` steps using only the last `batch_M = 8` frames.
   - Test `ema_score_i ← (1 - α) ema_score_i + α score_i` (`α ∈ {0.15, 0.25, 0.4}`) in both stationary (`exp1a`/`exp1b`) and switching (`exp2a`/`exp2b`) tasks to measure the variance-vs-adaptation-lag trade-off.

3. **H3 — `use_g_boot_in_lcb=True` with `beta = 2.0`:**
   - `model_return` (`g_boot`) got **`0.990`** accuracy in `exp1a` on the same rollouts where `value_aware_lcb` got `0.766` at `L = 20`.
   - Test `g_boot - max(beta - 1, 0) * delta_corrected - model_pen` with `beta = 2.0`: check if it retains `~0.98+` in `exp1a` while still crushing `Q_Overoptimistic` (`40.9 - 49.1 = -8.2`) in `exp1b`.

4. **H4 — Improved World Models (ACTIVE for Gate 3; optional rerun for Pong/Bowling later):**
   - Why `H_pong` currently has slight right-paddle drift at steps 25–40: `replay.npz` stores the last 250k transitions at `ε = 0.02`, so ~98% of transitions come from 2–3 actions (`UP`/`DOWN`/`NOOP`), leaving ~15 equivalent ALE actions under-sampled.
   - Now enabled in `scripts/utia_stage3_all_sources.sh` (without touching Gate 1/2 defaults):
     - Post-DQN **`50k` exploratory transitions (`ε = 0.35`)** saved separately to `replay_explore.npz` and mixed into training batches only (`--extra-prob 0.25`) so `val_buf` PSNR stays apples-to-apples with Gate 1.
     - **`base_channels = 48`**, **`total_steps = 80k`**, **`motion_weight = 10.0`**, **`p_ss_max = 0.80`**.
     - Milder **`reward_class_weights = 1.5, 0.8, 1.5`** to reduce probability bias on ambiguous frames.

5. **H5 — Non-Stationary Task Switching (`exp2a` & `exp2b`, Gate 4):**
   - `exp2a`: Cross-game switching `Pong ↔ SpaceInvaders ↔ StarGunner` — expected to decisively beat `sliding_bandit`.
   - `exp2b`: Same-visuals, action-permutation/reward shift (`Pong` with permuted actions) — isolates value error vs. pixel-only `model_only`.

6. **H6 — Online Bootstrapping with `H_0` (`exp3`, Gate 4):**
   - Test transfer speedup (`LSI`) on `Pong` and `Breakout` when `H_0` is learned online alongside `Q_0` (no oracle target model assumed).

7. **H7 — Model Imperfection Robustness (`exp4`, Gate 4):**
   - Train degraded `H_pong` models on `{5%, 15%, 30%, 60%}` of `replay.npz` and verify graceful degradation of `value_aware_lcb` vs. `value_error`.

8. **H8 — Coupled `(Q_i, H_i)` vs. Decoupled `(Q_i, H_best)` (illustrative ablation only):**
   - Run `--decoupled` as a secondary comparison figure/table while keeping coupled `(Q_i, H_i)` as the primary method.

9. **H9 — Reward Scale Generalization (`symlog_twohot` vs. `categorical_3`):**
   - Test `symlog_twohot` world models on unclipped-reward games (e.g., `Bowling`, `SpaceInvaders`, `StarGunner`) where raw score jumps vary widely.

10. **H10 — Stronger `Q_Bad_Consistent` Stress Test on Atari:**
    - On Atari `exp1b`, `Q_Bad_Consistent` had `q_val = -1.39` AND `delta_corr = 2.38` (off-policy rollout mismatch under `Q_Optimal` states).
    - Optional follow-up: include a small slice of `pi_bad` states in `H_pong` training data so `delta_corr(Q_Bad_Consistent)` drops near `0.0` (mirroring our exact-DP Tier-1 stress test where `value_error` gets `0.05%` and `value_aware_lcb` gets `95.7%`).

11. **H11 — Discount Factor `γ` vs. Optimal `L` Scaling Law:**
    - Verify empirically that the optimal horizon `L*` scales proportionally to the effective horizon `1 / (1 - γ)` (e.g., test `γ ∈ {0.95, 0.99}` across `L ∈ {5, 10, 20, 40, 60}`).

---

## 3. Running Scripts on UTIA (`panda`, `kajman`, `lachtan`, `tulen`)

### Always start / update code safely
```bash
cd ~/N-to-1
git pull
source .venv/bin/activate
nvidia-smi   # pick free GPU IDs, e.g. GPUS="0" or GPUS="0 1"
```

### Stage Reference
| Stage | Script | Purpose | Typical Command |
|---|---|---|---|
| **Setup (once)** | `scripts/setup_utia.sh` | Install `uv`, Python 3.12, `.venv` | `bash scripts/setup_utia.sh` |
| **Gate 1 (full)** | `scripts/utia_stage1_pong_pilot.sh` | Pong + Bowling DQN, WMs, FQE | `GPUS="0 1" bash scripts/utia_stage1_pong_pilot.sh` |
| **Gate 1 (WMs only)** | `scripts/utia_rerun_wms.sh` | Retrain `H_pong`, `H_bowling`, FQE | `GPUS="0 1" bash scripts/utia_rerun_wms.sh` |
| **Gate 1 (FQE only)** | `scripts/04_train_bad_consistent.py` | On-policy `NOOP` `Q_Bad_Consistent` | `CUDA_VISIBLE_DEVICES=0 python scripts/04_train_bad_consistent.py --env-id PongNoFrameskip-v4 --replay runs/atari_sources/pong/replay.npz --out-path runs/atari_sources/pong/q_bad_consistent.pt` |
| **Gate 2** | `scripts/utia_stage2_pong_exp1.sh` | Exp 1A/1B (3 seeds) + `L ∈ {1..60}` | `GPUS="0 1" bash scripts/utia_stage2_pong_exp1.sh` |
| **Gate 2B** | `scripts/utia_stage2b_high_L.sh` | `L ∈ {80, 100}` (3 seeds) + auto `BEST_L` fair baselines | `GPUS="0 1" bash scripts/utia_stage2b_high_L.sh` |
| **Gate 3** | `scripts/utia_stage3_all_sources.sh` | `SpaceInvaders`, `StarGunner`, `Breakout` DQNs + WMs (v1) | `GPUS="0 1" bash scripts/utia_stage3_all_sources.sh` |
| **Gate 3 (WM v2)** | `scripts/utia_stage3_wm_v2.sh` | Upgraded v2 WMs into `*_v2` dirs (auto `bf16`/`fp16`) | `GPUS="0 1" bash scripts/utia_stage3_wm_v2.sh` |
| **Gate 4A (Pilot)** | `scripts/utia_stage4a_pilot.sh` | 1-seed `exp2a`, `exp2a_hard` (Opt+Partial), `exp2b` (`UP↔DOWN`) at `L=60`, `k=8` | `GPUS="1" bash scripts/utia_stage4a_pilot.sh` |
| **Gate 4 (Full)** | `scripts/utia_stage4_full_sweeps.sh` | 3-seed 2-cycle `exp2a`/`exp2a_hard`/`exp2b` (+ `W=500` SW-UCB), `exp3` (`Pong` + `onlineH0` + `Breakout`), `exp4` | `GPUS="0 1" USE_WM_V2=1 STAGES="exp2a exp2a_hard exp2b" bash scripts/utia_stage4_full_sweeps.sh` |

> **Gate 4 multi-server split:** Run `STAGES="exp2a exp2a_hard exp2b"` on `lachtan` and `STAGES="exp3 exp4"` on `kasuar` (set `USE_WM_V2=1` once v2 models win on GIF/`rew_mae`, and override `WM_SG=runs/atari_wms/star_gunner_v2_a5000/world_model.pt` if kept in that dir).

### Switching servers cleanly (shared NFS home)
1. Stop old server first so two hosts don't overwrite the same files:
   ```bash
   pkill -f utia_stage
   pkill -f 05_run_atari_experiment.py
   ```
2. On the new server (`kajman` / `lachtan` / `tulen`):
   ```bash
   cd ~/N-to-1 && nvidia-smi
   GPUS="0 1" bash scripts/utia_stage2b_high_L.sh   # resumable scripts skip completed .json files
   ```

---

## 4. Live Progress Monitoring Cheat-Sheet

### Regenerate & print the full summary report anytime
```bash
source .venv/bin/activate && python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/live && cat reports/live/report.md
```

### Gate 2 / 2B (experiment rollouts)
```bash
# Count completed result JSONs (excluding *_meta.json!)
ls runs/atari_exps/gate2/*.json 2>/dev/null | grep -v '_meta.json' | wc -l    # out of 54
ls runs/atari_exps/gate2b/*.json 2>/dev/null | grep -v '_meta.json' | wc -l   # out of 21 (if BEST_L != 20)

# Live episode progress (X / 15 or X / 20) for active jobs
wc -l runs/atari_exps/gate2b/*_episodes.jsonl | tail -n 10
ls -lt runs/atari_exps/gate2b/*_episodes.jsonl | head -n 6

# Check automatically chosen BEST_L
cat reports/gate2b/best_L.txt

# GPU activity
nvidia-smi
```

### Gate 1 / 3 (DQN training)
```bash
tr '\r' '\n' < logs/g3_dqn_si.log | tail -n 5
tr '\r' '\n' < logs/g3_dqn_sg.log | tail -n 5
tr '\r' '\n' < logs/g3_dqn_breakout.log | tail -n 5
grep '"eval"' runs/atari_sources/space_invaders/metrics.jsonl | tail -n 8
```

### Gate 1 / 3 (World Model training)
```bash
tr '\r' '\n' < logs/g3_wm_si.log | tail -n 5
tail -n 10 runs/atari_wms/space_invaders/metrics.jsonl
tail -n 10 runs/atari_wms/star_gunner/metrics.jsonl
tail -n 10 runs/atari_wms/breakout/metrics.jsonl
```

### Check `tmux` / running processes
```bash
tmux ls
tmux attach -t 0          # or whatever session name
ps aux | grep python | grep -v grep
```
*(In PuTTY, if `Ctrl+b` doesn't detach tmux, you can just close the PuTTY window — tmux keeps running in the background — or use a second PuTTY session to monitor.)*

### Download reports back to Windows laptop (PowerShell)
```powershell
scp -r ruman@panda.utia.cas.cz:~/N-to-1/reports/gate2b c:\Users\marko\PycharmProjects\N-to-1\reports\gate2b
scp -r ruman@panda.utia.cas.cz:~/N-to-1/reports/gate3  c:\Users\marko\PycharmProjects\N-to-1\reports\gate3
scp -r ruman@panda.utia.cas.cz:~/N-to-1/reports/gate4  c:\Users\marko\PycharmProjects\N-to-1\reports\gate4
```
