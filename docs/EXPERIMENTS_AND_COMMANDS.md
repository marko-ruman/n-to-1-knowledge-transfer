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
| **Gate 4 (Full)** | `scripts/utia_stage4_full_sweeps.sh` | 3-seed 2-cycle `exp2a`/`exp2a_hard` (`M=16`)/`exp2b` (+ `W=500` SW-UCB), `exp1_bandit_refresh`, `exp3`, `exp4` | `GPUS="0 1" USE_WM_V2=1 STAGES="exp1_bandit_refresh exp2a exp2a_hard" bash scripts/utia_stage4_full_sweeps.sh` |
| **Gate 4 (Exp 3 Overtake)** | `scripts/utia_stage4_exp3_overtake.sh` | Figure-5 overtake suite: Pong (`800k`) & Breakout (`500k`), `train_freq=2`, multi-step `onlineH0`, `q0_eval` every 25k, plus `exp4` | `GPUS="0 1" RUN_EXP4=1 bash scripts/utia_stage4_exp3_overtake.sh` |
| **Gate 5 (Defense Probe)** | `scripts/07_probe_ale_difficulties.py` | ~30s zero-shot probe across ALE modes/difficulties (`Pong d=2,3`, `Breakout d=1`, `SI m=1,d=1`) | `python scripts/07_probe_ale_difficulties.py --episodes 5 --out-dir reports/gate5_defense` |
| **Gate 5 (Defense Extras)** | `scripts/utia_stage5_defense_extras.sh` | `probe`, `bpr`, `two_stage` (`O(N+K·L)`), `jsrl`, `exp5` (no $Q^*$ in library), optional `seeds5` (seeds 3 & 4) | `GPUS="0 1" STAGES="probe bpr two_stage jsrl exp5" bash scripts/utia_stage5_defense_extras.sh` |
| **Gate 5 (Clean Exp 3 Overtake)** | `scripts/utia_stage5_exp3_clean_overtake.sh` | Non-colliding Pong `800k` Fig. 5 overtake: `sharedH` (`lcb`/`ve`), `jsrl`, `onlineH0_eps250k` (fixes early `eps` starvation), optional `RUN_BREAKOUT=1` | `GPUS="0 1" bash scripts/utia_stage5_exp3_clean_overtake.sh` |
| **Gate 5 (Explore Exp 3/Exp 5 Overtake)** | `scripts/utia_stage5_exp3_explore_overtake.sh` | Non-JSRL, non-CQL handover using decaying episodic `Q_Scratch` exploration (`p_exp: 0.45→0.0`) + separate `ε_q0` while keeping `value_aware_lcb` untouched on all exploit episodes (Pong `800k` + Breakout `d=1` `500k`) | `GPUS="0" SEEDS="0" bash scripts/utia_stage5_exp3_explore_overtake.sh` |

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

---

## 5. PhD Defense Objection-to-Evidence Map (All 4 Reviewers)

### 4-Reviewer Scoreboard
| Reviewer | Verdict (as written) | Core Focus |
|---|---|---|
| **Prof. Juan A. Rodríguez-Aguilar** (IIIA-CSIC, Barcelona; EurAI Fellow) | **Strong YES** — recommends defense & Ph.D. | High-level praise of dual mastery (Bayesian + Deep RL) & honest limitation framing; expect big-picture synthesis questions (how Part I & II fit in one agent, resource-constraint framing, future multi-agent direction). |
| **doc. Ing. Ondřej Straka, Ph.D.** (ZČU Plzeň) | **YES** — recommends defense | Constructive technical questions on Paper B (time-invariance verification), Paper C/D (dynamic-weight baselines, non-MR data, Taylor accuracy), Paper E (Q-loss as regularizer), Paper F (#9 `Q^{π_Q}` vs. `Q*`, #10 degraded WMs & scaling `N`). |
| **Assoc. Prof. Petr Novotný** (MU Brno) | **Leans NO** *(defers final vote to defense discussion)* | Hates overselling; wants multi-seed rigor (`≥5 seeds`, `rliable` CIs), hyperparameter justification, ablations, related-but-different task (`exp5` / Exp 6), MoE/CWM comparison on non-MR data, and **2018 MSc thesis vs. Papers C–D diff**. |
| **doc. Ing. Tomáš Pevný, Ph.D.** (ČVUT Praha) | **NO** *(in present form — 2nd review after 1 yr)* | Wants (1) full prior-art positioning (Papers C–F), (2) established benchmarks (UCI/BSDS300, ALE modes/difficulties), and (3) real baselines + multi-seed (`BPR`, `SF+GPI`, `JSRL`, `Oracle`; `PCs/flows/AR`). |

### Paper F Objection-to-Evidence Map (Active in This Repo)

| Opponent & Objection | Evidence / Experiment | Script / Selector |
|---|---|---|
| **Straka #9 & Defense Q2:** Corrected Theorem 1 measures internal consistency ($Q^{\pi_Q}$), not optimality ($Q^*$) | Exact telescoping identity (`2.66e-15` residual) + `Q_Bad_Consistent` stress test: `value_error` fails (`0.122, -19.71` on Atari `exp1b`), `value_aware_lcb` succeeds (`0.905, +16.89`). | `01_verify_tabular.py` (Exp 0, 1B), `05_run_atari_experiment.py` (`exp1b`) |
| **Straka #10:** Behavior with less accurate world models | Pong data-fraction curve (`5%, 15%, 30%, 60%` replay) + Exact-DP noise heatmap (`sigma in [0, 0.5]`) + `v1` vs `v2` WM ablation (`eps_m` halved, `eps_r` -69%). | `exp4` (`utia_stage4_exp3_overtake.sh`), `01_verify_tabular.py` (Exp 4) |
| **Straka #10 & Novotný Q6:** Practical scalability to larger libraries $N$ / filter-then-rank | `TwoStageValueAwareLCBSelector` (`O(N + K·L)` with exact tie preservation): Exact-DP `N in {4, 10, 20, 50}` (`K=3`) + Atari `exp2a_hard` (`N=6, K=2`, ~3× rollout reduction). | `criteria.py` (`two_stage_lcb`), `01_verify_tabular.py` (Exp 5), `utia_stage5_defense_extras.sh` (`two_stage`) |
| **Novotný #1:** Multi-seed rigor & CIs (`rliable`, Agarwal et al. 2021) | 20 seeds (Exact-DP) + 3 seeds (Atari) with bootstrap 95% CIs + IQM (`exp1b`/`exp2a`/`exp2b` CI widths `<0.02`); optional `seeds5` stage adds seeds `3, 4` for `exp1b` & `exp2b`. | `06_analyze_runs.py`, `utia_stage5_defense_extras.sh` (`seeds5`) |
| **Novotný #2:** Hyperparameter selection (`L`, `w_M`, `M`) & interaction cost | 8-point `L in {1..100}` sweep (flat plateau `[40, 100]`), universal `w_M=6.0` scale-invariant penalty, `batch_M=8/16` accounting. | Gate 2B (`L` sweep), `criteria.py` |
| **Novotný (ablations & baselines):** `naive_td`, `model_only`, term-by-term ablations | Every main table includes `naive_td`, `model_only`, `value_error`, `model_return`, `sliding_bandit` (`W=50` & `W=500`), and `value_aware_lcb`. | `exp1a`, `exp1b`, `exp2a`, `exp2a_hard`, `exp2b` |
| **Novotný #5 & Pevný Ref. [19]:** Related-but-different task (NO $Q^*$ in library) | **Atari ALE difficulty/mode transfer (`exp5`)**: reuse `(Q_opt, H)` from easy default `(m=0,d=0)` to jumpstart & overtake on harder `Pong d=2/3` / `Breakout d=1` / `SI m=1`. **Exact-DP Exp 6**: shifted goal `(1,5) -> (1,4)`. | `07_probe_ale_difficulties.py`, `utia_stage5_defense_extras.sh` (`exp5`), `01_verify_tabular.py` (Exp 6) |
| **Pevný (missing baselines):** BPR [Rosman 2016], SF+GPI [Barreto 2017], JSRL [Uchendu 2023], Oracle | Implemented `bpr`, `jsrl`, `oracle` for **both** Atari & Exact-DP. **SF+GPI excluded on Atari** due to incompatible assumptions (see defense note below); tested in controlled tabular Exp 6. | `criteria.py` (`bpr`, `jsrl`), `01_verify_tabular.py` (`TabularSFGPI`), `utia_stage5_defense_extras.sh` (`bpr`, `jsrl`) |
| **Novotný (overselling):** `"99% reduction"` reflects optimal $Q$ in library | Acknowledge explicitly: `exp1a`/`exp2a` measure *skill identification*, while genuine *transfer speedup & overtaking* are measured in `exp3` (`Pong 800k`, `Breakout 500k` w/ multi-step `onlineH0` & `q0_eval`) and `exp5`. | `utia_stage4_exp3_overtake.sh`, `utia_stage5_defense_extras.sh` (`exp5`) |

### Non-Paper-F Defense Action Checklist (Papers A–E & Synthesis)
- **Prof. Rodríguez-Aguilar (synthesis prep — 1 slide):**
  - Concrete 30-second pipeline showing how **Part I** (recursive Mixture Ratio as small-data online model) feeds **Part II** (N-to-1 value-aware skill selector) in one agent.
  - Exact resource-constraint table (switching/cognitive cost in A–B, single-pass online data/memory in C–D, target-task samples/compute in E–F) — explicitly *without* overselling them as a single unified algorithm.
  - Future direction: non-stationary / multi-agent / social settings (connects naturally to IIIA-CSIC).
- **Papers A–B (scope & Paper B Q1):** Frame calmly as bounded-scope MDP formulation / early PhD context (note Novotný recommends evaluating core contribution on C–F). Answer Straka's Paper B question honestly on whether proposer stationarity / transition accuracy was directly validated.
- **Papers C–D (Mixture Ratios — separate repo, CPU-only):** Full agent handoff brief saved in `docs/MIXTURE_RATIO_AGENT_BRIEF.md` (covers non-MR data, `MoE` / `GMAR` / `AR` / `PC` baselines, Taylor-vs-MC accuracy, $|c|, |O|$ scaling, and real-world/UCI benchmarks). **Bring 2018 MSc thesis PDF + 1-slide diff table (`MSc 2018 → ICCAIRO 2019 (D) → IJACSP 2021 (C)`)** per Novotný #3 & Q1!
- **Paper E (1-to-1 RL-CycleGAN — separate repo & agent brief saved in `docs/ONE_TO_ONE_AGENT_BRIEF.md`):**
  - Reuses existing `N-to-1` read-only `pong` and `breakout` checkpoints (`q_best.pt`, `world_model.pt`, `replay*.npz`) — zero source pretraining.
  - Non-rotation unbiased CoordConv+Attention generator across `Pong-FlipContrast`, `Breakout-Clutter`, `Pong-FlipClutter`, and `Pong-Rot90` (5 seeds, identical `λ_Cyc`, unsupervised checkpoint selection, `|M_T|` offset on x-axis), plus `L1`/`L2` (Q2) and expert/mixed `M_S` (Q3) ablations.
  - Literature matrix covering **Gamrian & Goldberg (2019)**, **RL-CycleGAN (Rao 2020)**, **RetinaGAN (Ho 2021)**, **Zhang et al. (2021)**, **PAD (2021)**, **ILA (2022)**, and **SCMA (2025)**.
  - Direct, non-defensive answers to **Novotný Q2–Q5**, **Straka #7–#8**, **`λ_Q = 0`** on Rotated Pong, and the old **`rotation` layer** inductive bias.

### Exact-DP Verification Results Snapshot (20 Seeds, `L = 20`)
Full report: `runs/tier1_verification/tier1_report.md` | Plots: `runs/tier1_verification/exp5_scalability_N.png`, `runs/tier1_verification/exp6_cross_task_transfer.png`.

#### Exp 1B — Adversarial Static Selection (`Q_Bad_Consistent` + `Q_Overoptimistic`, 20 seeds)
*(Note: `exp1b` below predates the addition of `bpr` and `two_stage_lcb`, which are evaluated across `N in {4, 10, 20, 50}` in Exp 5 and on cross-task transfer in Exp 6.)*
| Method | Accuracy IQM [95% CI] | Return IQM [95% CI] |
|---|---:|---:|
| `oracle` | `0.988 [0.987, 0.990]` | `9.03 [9.00, 9.05]` |
| `naive_td` | `0.412 [0.340, 0.512]` | `2.49 [-0.87, 5.67]` |
| `model_only` | `0.202 [0.194, 0.209]` | `-4.18 [-4.91, -3.11]` |
| `sliding_bandit` | `0.278 [0.165, 0.521]` | `-1.84 [-3.96, 1.90]` |
| `value_error` | `0.001 [0.000, 0.001]` | `-5.00 [-5.00, -5.00]` |
| `model_return` | `0.001 [0.000, 0.003]` | `-5.00 [-5.00, -4.89]` |
| `value_aware_lcb` | **`0.957 [0.939, 0.966]`** | **`8.96 [8.90, 9.01]`** |

#### Exp 5 — Practical Scalability (`N` in `{4, 10, 20, 50}`, `two_stage_lcb` `K=3`, 20 seeds)
| Method | `N` | Accuracy [95% CI] | Avg Rollouts/Dec | Decision ms |
|---|---:|---:|---:|---:|
| `value_aware_lcb` | 4 | `0.938 [0.929, 0.947]` | `4.00` | `2.253` |
| `value_aware_lcb` | 10 | `0.886 [0.865, 0.906]` | `10.00` | `4.901` |
| `value_aware_lcb` | 20 | `0.884 [0.862, 0.903]` | `20.00` | `9.035` |
| `value_aware_lcb` | 50 | `0.869 [0.847, 0.887]` | `50.00` | `36.952` |
| `two_stage_lcb` | 4 | `0.938 [0.921, 0.953]` | **`3.04`** | `2.352` |
| `two_stage_lcb` | 10 | `0.910 [0.892, 0.928]` | **`3.04`** | `2.597` |
| `two_stage_lcb` | 20 | `0.917 [0.900, 0.933]` | **`3.01`** | `3.286` |
| `two_stage_lcb` | 50 | **`0.908 [0.887, 0.924]`** | **`3.32`** *(15.1× fewer)* | **`9.092`** *(4.1× faster)* |
| `value_error` | 4 → 50 | `0.003` → `0.000` | `4.00` → `50.00` | `2.491` → `27.385` |
| `bpr` | 4 → 50 | `0.241` → `0.019` | `0.00` | `0.231` → `2.641` |

#### Exp 6 — Cross-Task Shifted-Goal Transfer (NO Optimal Skill in Library; `(1,4) → (1,5)`, 20 seeds)
| Method | First-10 Jumpstart [95% CI] | Overall Return [95% CI] | Final-10 Overtake [95% CI] |
|---|---:|---:|---:|
| `value_aware_lcb` | `7.50 [6.81, 8.03]` | `8.56 [8.43, 8.68]` | `8.82 [8.58, 8.97]` |
| `two_stage_lcb` | **`7.88 [7.44, 8.18]`** | **`8.58 [8.47, 8.68]`** | `8.85 [8.62, 8.99]` |
| `value_error` | `2.00 [0.83, 3.18]` | `7.43 [7.18, 7.70]` | `8.83 [8.67, 8.94]` |
| `model_only` | `5.75 [5.13, 6.39]` | `8.15 [7.97, 8.33]` | **`8.94 [8.88, 9.00]`** |
| `bpr` | `-0.39 [-1.86, 1.24]` | `2.83 [0.40, 5.22]` | `3.52 [0.69, 6.28]` |
| `jsrl` | `5.66 [4.65, 6.58]` | `8.22 [8.02, 8.41]` | `8.85 [8.67, 8.97]` |
| `sf_gpi` *(source-MDP SFs)* | `-4.28 [-4.55, -4.02]` | `-4.84 [-4.87, -4.81]` | `-4.94 [-5.00, -4.81]` |
| `q_scratch_only` | `-5.13 [-6.10, -3.97]` | `5.17 [4.71, 5.63]` | `8.67 [8.36, 8.90]` |
| `best_static_source` | `4.41 [3.53, 5.21]` | `4.87 [4.59, 5.15]` | `4.70 [3.91, 5.49]` |

> **Defense note — Why SF+GPI (Barreto et al., 2017) is not compared on Atari:**
> - **Incompatible assumptions:** SF+GPI assumes **shared transition dynamics and terminal structure** across tasks and a **linear reward decomposition** ($r(s, a, s') = \phi(s, a, s')^\top w$) so that precomputed successor features $\psi^{\pi_i}$ remain valid on the target task. Across distinct Atari games (or variants with altered physics/termination), these assumptions do not hold — adapting SF+GPI there would mean artificially bending the method outside its regime rather than running a fair baseline.
> - **Controlled tabular evidence (Exp 6):** When successor features $\psi^{\pi_i}$ are strictly precomputed on each source MDP (no target-dynamics/terminal leakage), `sf_gpi` fails here (`-4.84`) because `src1` treats `(1,4)` as absorbing (`done_mask[(1,4)] = True`), leaving `(1,5)` unvisited under uniform `-0.1` step penalties. Under Barreto et al. (2017)'s stronger assumption of exact shared dynamics & known target terminal mask, `TabularSFGPI` achieves `~9.00` (5-seed check).
> - **Ready-to-use rebuttal phrasing:** *"SF+GPI assumes shared transition dynamics and linear reward decomposition across tasks, which does not hold across distinct Atari games or variants with changed termination/physics. Rather than artificially bending it on Atari, we verified its exact behavior in the controlled tabular setting (succeeds with known target dynamics/terminals at `~9.00`; fails without target-dynamics leakage at `-4.84`). On Atari, we compare against methods that share our assumptions: **BPR** (Rosman 2016), **JSRL** (Uchendu 2023), and **SW-UCB**."*
