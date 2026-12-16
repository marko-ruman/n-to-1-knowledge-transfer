# N-to-1 Knowledge Transfer in RL via Adaptive Q-Function Selection

Scientific re-implementation, theoretical correction, and two-tier experimental verification suite for **Ruman & Guy (IEEE Access, 2026)**, *"N-to-1 Knowledge Transfer in Reinforcement Learning via Adaptive Q-Function Selection"*, extended with:

1. **Exact Theoretical Grounding (Fujimoto et al., ICML 2022):** Corrects Theorem 1 from $Q^*$ to $Q^{\pi_Q}$, eliminates the spurious $\frac{1}{1-\gamma}$ factor in finite-horizon rollouts, adds per-rollout absolute value error aggregation, terminal-state (`done`) continuation masking, and decoupled $(\epsilon_s, \epsilon_r, \epsilon_d)$ model error.
2. **Value-Aware Lower-Confidence-Bound (LCB) Selection:** Incorporates actual $Q$-values with finite-horizon truncation correction $\frac{1}{1 - \text{alive}_L \gamma^L}$ to defeat both consistent-but-terrible policies (`Q_Bad_Consistent`) and overestimation hacking (`Q_Overoptimistic`).
3. **Configurable Rollout Horizon $L$:** Arbitrary rollout horizons ($L \ge 1$) with no hardcoded $L=20$ constraint.
4. **Two-Tier Experimental Verification:**
   - **Tier 1 (Exact-DP Tabular MDPs):** Exact verification of Theorem 1, telescoping identity, adversarial distractors, non-stationary dynamics/reward shifts, and bootstrapping with online-learned $H_0$.
   - **Tier 2 (Full Atari ALE on `full_action_space=True`):** Double DQN source/partial/FQE-adversarial policies, SimPLe-inspired Residual U-Net world models $H_i$ with FiLM action conditioning & multi-step scheduled sampling, and multi-GPU UTIA launchers (`panda`, `kajman`, `tulen`).

## Quickstart

### Local Setup (Windows / CPU or GPU)
```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
.venv\Scripts\pytest -v
.venv\Scripts\python scripts/01_verify_tabular.py --seeds 20
```

### UTIA Server Setup (`panda` / `kajman` / `tulen`)
```bash
bash scripts/setup_utia.sh
bash scripts/utia_launch.sh
```
