# UTIA Server Execution & Feedback Workflow (`panda` / `kajman` / `tulen`)

This workflow keeps heavy GPU runs on UTIA (`2x NVIDIA L40S 48GB`) while letting you send tiny **feedback packs** (`reports/gateX/` — only a few MB of markdown, JSON tables, plots, and rollout GIFs) back to your laptop so we can inspect diagnostics and tune the algorithm between stages.

---

## Step 1: Push Project from Your Laptop to Git

From `c:\Users\marko\PycharmProjects\N-to-1` (after creating an empty repo on GitHub/GitLab/UTIA Git):
```powershell
git remote add origin <YOUR_GIT_REPO_URL>
git push -u origin main
```

---

## Step 2: Connect to UTIA (`panda` or `kajman`) & Set Up `.venv`

1. SSH to UTIA (replace `<user>` with your UTIA username):
   ```bash
   ssh <user>@panda.utia.cas.cz
   ```
2. Start a persistent `tmux` session (so jobs survive SSH disconnects):
   ```bash
   tmux new -s n_to_1
   ```
3. Clone and set up the environment:
   ```bash
   git clone <YOUR_GIT_REPO_URL> N-to-1
   cd N-to-1
   bash scripts/setup_utia.sh
   ```
   Verify `pytest -v` passes (`13 passed`) and `CUDA: True NVIDIA L40S` is printed.

---

## Step 3: Run Gated Experiments & Share Feedback Packs

### Gate 1 — Pong + Bowling Pilot (Sources, World Models, FQE `Q_Bad_Consistent`)
```bash
bash scripts/utia_stage1_pong_pilot.sh
```
Monitor while running (in a second terminal or `tmux` pane):
```bash
watch -n 5 nvidia-smi
tail -f logs/g1_dqn_pong.log
```
Or check live metrics anytime before completion:
```bash
source .venv/bin/activate
python scripts/06_analyze_runs.py --runs-dir runs --out-dir reports/live
```
When Gate 1 finishes, pull `reports/gate1/` to your laptop (from a local Windows PowerShell window):
```powershell
scp -r <user>@panda.utia.cas.cz:~/N-to-1/reports/gate1 .\reports\gate1
```
**Share `reports/gate1/report.md` and `reports/gate1/gifs/` here** so we verify:
- `Pong` reaches ~+18–21 raw score and `Bowling` converges cleanly.
- World-model rollout PSNR stays high across `K=40` steps and the Pong ball remains sharp in the GIF!

---

### Gate 2 — Pong Exp 1A/1B + Horizon $L$ Sweep (`L ∈ {1, 5, 10, 20, 40, 60}`)
```bash
bash scripts/utia_stage2_pong_exp1.sh
```
Pull `reports/gate2/` to your laptop:
```powershell
scp -r <user>@panda.utia.cas.cz:~/N-to-1/reports/gate2 .\reports\gate2
```
**Share `reports/gate2/report.md`** — its Section 4 per-candidate diagnostics (`q_val`, `delta_corrected`, `eps_s`, `eps_r`, `score`) let us inspect and calibrate `(w_s, w_r, w_M, beta, L)` on real Atari CNNs before launching the large multi-game runs!

If we adjust code or hyperparameters locally, push the update and pull on UTIA:
```powershell
# On laptop:
git add -A; git commit -m "Tune Atari LCB weights"; git push
```
```bash
# On UTIA:
git pull
```

---

### Gate 3 — Train Remaining Atari Sources (`SpaceInvaders`, `StarGunner`, `Breakout`)
```bash
bash scripts/utia_stage3_all_sources.sh
```
Pull `reports/gate3/` to verify all 5 game models & rollout GIFs:
```powershell
scp -r <user>@panda.utia.cas.cz:~/N-to-1/reports/gate3 .\reports\gate3
```

---

### Gate 4 — Full 5-Seed Sweeps (Exp 2A/2B, Exp 3 Online-$H_0$, Exp 4 Robustness)
```bash
bash scripts/utia_stage4_full_sweeps.sh
```
Pull final `reports/gate4/`:
```powershell
scp -r <user>@panda.utia.cas.cz:~/N-to-1/reports/gate4 .\reports\gate4
```
