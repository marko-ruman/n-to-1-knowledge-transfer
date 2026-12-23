"""Tier-1 Exact Ground-Truth MDP Verification Suite (runs in minutes, 20+ seeds)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from n_to_1.envs.tabular_mdp import GridworldSpec, StochasticGridworldMDP, SwitchingTabularEnv
from n_to_1.evaluation.metrics import (
    bootstrap_ci,
    jumpstart_improvement,
    learning_speed_improvement,
    paired_significance_test,
    time_to_threshold,
)
from n_to_1.evaluation.plotting import (
    plot_bootstrapping_with_switches,
    plot_curves_with_ci,
    plot_method_bars,
    plot_sensitivity_heatmap,
    plot_theorem1_verification,
)
from n_to_1.selection.criteria import build_selector
from n_to_1.selection.rollout_engine import evaluate_candidates_tabular
from n_to_1.types import CandidateSkill, SelectionConfig, Transition
from n_to_1.world_models.tabular_model import TabularQLearner, TabularWorldModel


SELECTORS_STANDARD = [
    "oracle",
    "naive_td",
    "model_only",
    "sliding_bandit",
    "bpr",
    "value_error",
    "model_return",
    "value_aware_lcb",
    "two_stage_lcb",
]


class TabularSFGPI:
    """Exact Successor Features + Generalized Policy Improvement (Barreto et al., 2017).

    Assumes identical transition dynamics across tasks (r = phi(s')^T w with one-hot phi).
    """

    def __init__(
        self,
        source_mdps: list[StochasticGridworldMDP],
        source_qs: list[np.ndarray],
        gamma: float = 0.95,
        ridge_lam: float = 0.5,
    ) -> None:
        self.S = source_mdps[0].num_states
        self.A = source_mdps[0].num_actions
        self.gamma = float(gamma)
        self.ridge_lam = float(ridge_lam)
        self.counts = np.zeros(self.S, dtype=np.float64)
        self.sum_r = np.zeros(self.S, dtype=np.float64)

        eye_s = np.eye(self.S, dtype=np.float64)
        self.psi_list: list[np.ndarray] = []
        for src_mdp, q_src in zip(source_mdps, source_qs):
            alive = (~src_mdp.done_mask).astype(np.float64)
            pi = np.argmax(q_src, axis=1)
            p_pi = src_mdp.P[np.arange(self.S), pi]  # [S, S]
            # Terminal rows have zero future successor features
            p_pi_masked = p_pi * alive[:, None]
            phi_pi = p_pi_masked @ eye_s
            v_psi = np.linalg.solve(eye_s - self.gamma * p_pi_masked, phi_pi)  # [S, S]
            psi_sa = np.einsum("san,nm->sam", src_mdp.P, eye_s + self.gamma * (alive[:, None] * v_psi))
            psi_sa[src_mdp.done_mask] = 0.0
            self.psi_list.append(psi_sa)
        self.psi_stack = np.stack(self.psi_list, axis=0)  # [K, S, A, S]

    def update(self, next_state: int, reward: float) -> None:
        ns = int(next_state)
        self.counts[ns] += 1.0
        self.sum_r[ns] += float(reward)

    def q_gpi(self) -> np.ndarray:
        w = self.sum_r / (self.counts + self.ridge_lam)
        # [K, S, A]
        q_all = np.einsum("ksam,m->ksa", self.psi_stack, w)
        return np.max(q_all, axis=0)


def _make_source_distractor_mdp(seed: int) -> StochasticGridworldMDP:
    spec = GridworldSpec(
        start_pos=(1, 1),
        goal_pos=(5, 5),
        hazard_pos=(1, 5),
        slip_prob=0.25,
        action_perm=(2, 3, 0, 1),  # inverted controls!
        max_steps=50,
    )
    return StochasticGridworldMDP(spec=spec, seed=seed)


def _run_episode_with_selector(
    env: StochasticGridworldMDP | SwitchingTabularEnv,
    candidates: list[CandidateSkill],
    selector,
    oracle_index: int,
    rng: np.random.Generator,
    recent_transitions: list[Transition],
    epsilon: float = 0.02,
    q0_learner: TabularQLearner | None = None,
    h0_model: TabularWorldModel | None = None,
    q0_index: int | None = None,
) -> tuple[float, float, float]:
    """Run one episode, returning (total_return, oracle_selection_acc, q0_fraction)."""
    s = env.reset()
    done = False
    ep_ret = 0.0
    oracle_hits = 0
    q0_hits = 0
    steps = 0

    while not done:
        if len(recent_transitions) >= selector.config.batch_M:
            res = selector.select(candidates, recent_transitions, oracle_index=oracle_index)
            chosen_idx = res.selected_index
        else:
            chosen_idx = int(rng.integers(len(candidates)))

        if chosen_idx == oracle_index:
            oracle_hits += 1
        if q0_index is not None and chosen_idx == q0_index:
            q0_hits += 1

        q_chosen = candidates[chosen_idx].q_fn
        if rng.random() < epsilon:
            a = int(rng.integers(q_chosen.shape[1]))
        else:
            a = int(np.argmax(q_chosen[s]))

        ns, r, done = env.step(a)
        tr = Transition(state=s, action=a, reward=r, next_state=ns, done=done)
        recent_transitions.append(tr)
        if len(recent_transitions) > max(64, selector.config.batch_M * 4):
            recent_transitions.pop(0)

        selector.observe_reward(chosen_idx, r, done)
        if q0_learner is not None:
            q0_learner.update(s, a, r, ns, done, replay_updates=8)
        if h0_model is not None:
            h0_model.update(s, a, r, ns, done)

        ep_ret += r
        s = ns
        steps += 1

    acc = oracle_hits / max(steps, 1)
    q0_frac = q0_hits / max(steps, 1)
    return ep_ret, acc, q0_frac


def verify_theorem1(out_dir: Path, gamma: float = 0.95, n_seeds: int = 20) -> dict:
    """Exp 0: Numerically verify Theorem 1 (Q - Q^{pi_Q} vs Q - Q*) across horizons L."""
    horizons = [1, 3, 5, 10, 20, 40, 60, 100]
    mdp = StochasticGridworldMDP(seed=0)
    h_exact = TabularWorldModel.from_mdp(mdp, mode="sample", seed=0, name="H_exact")

    err_vs_pi = np.zeros((n_seeds, len(horizons)), dtype=np.float64)
    err_vs_star = np.zeros((n_seeds, len(horizons)), dtype=np.float64)
    telescoping_diff = []

    for s_idx in range(n_seeds):
        q_partial = mdp.make_partial_q(gamma=gamma, episodes=20, seed=s_idx + 100)
        exact = mdp.compute_exact_errors(q_partial, gamma=gamma)
        delta_pi_true = exact["delta_pi"]
        delta_star_true = exact["delta_star"]

        # Sample non-terminal state-action probes
        rng = np.random.default_rng(s_idx)
        valid_states = [s for s in range(mdp.num_states) if not mdp.done_mask[s] and mdp.state_to_pos(s) not in mdp.wall_set]
        probe_states = rng.choice(valid_states, size=10, replace=True)

        for h_idx, L in enumerate(horizons):
            # Average across M_mc=32 rollouts to check expectation convergence, AND check single-rollout telescoping
            pi_errs = []
            st_errs = []
            for s0 in probe_states:
                a_greed = int(np.argmax(q_partial[int(s0)]))
                # Exact analytical L-step expectation under P^{pi_Q}
                delta_hat_exact = mdp.exact_l_step_expected_value_error(q_partial, int(s0), L=L, gamma=gamma)
                pi_errs.append(abs(delta_hat_exact - float(delta_pi_true[int(s0), a_greed])))
                st_errs.append(abs(delta_hat_exact - float(delta_star_true[int(s0), a_greed])))

                # Verify single-rollout telescoping algebra via rollout_engine
                tr = Transition(state=int(s0), action=a_greed, reward=0.0, next_state=int(s0), done=False)
                cfg = SelectionConfig(horizon_L=L, batch_M=1, gamma=gamma, error_mode="signed_abs")
                diags, _ = evaluate_candidates_tabular(
                    [CandidateSkill("Q_p", q_partial, h_exact)], [tr], cfg
                )
                d = diags[0]
                telescoping_diff.append(abs(d.delta_signed_mean - (d.q_val - d.g_boot)))

            err_vs_pi[s_idx, h_idx] = float(np.mean(pi_errs))
            err_vs_star[s_idx, h_idx] = float(np.mean(st_errs))

    plot_theorem1_verification(
        horizons=horizons,
        err_vs_pi_mean=err_vs_pi.mean(axis=0),
        err_vs_pi_std=err_vs_pi.std(axis=0),
        err_vs_star_mean=err_vs_star.mean(axis=0),
        err_vs_star_std=err_vs_star.std(axis=0),
        save_path=out_dir / "exp0_theorem1_verification.png",
    )
    return {
        "horizons": horizons,
        "err_vs_pi_mean": err_vs_pi.mean(axis=0).tolist(),
        "err_vs_star_mean": err_vs_star.mean(axis=0).tolist(),
        "max_telescoping_residual": float(np.max(telescoping_diff)),
    }


def run_exp1_static(
    out_dir: Path,
    adversarial: bool,
    gamma: float = 0.95,
    n_seeds: int = 20,
    n_episodes: int = 15,
    horizon_L: int = 20,
) -> dict:
    """Exp 1A (standard) & Exp 1B (adversarial Q_Bad_Consistent + Q_Overoptimistic)."""
    label = "exp1b_adversarial" if adversarial else "exp1a_standard"
    returns_by_method: dict[str, list[float]] = {m: [] for m in SELECTORS_STANDARD}
    accs_by_method: dict[str, list[float]] = {m: [] for m in SELECTORS_STANDARD}

    for seed in range(n_seeds):
        mdp = StochasticGridworldMDP(GridworldSpec(max_steps=50), seed=seed)
        other_mdp = _make_source_distractor_mdp(seed=seed + 1000)

        h_target = TabularWorldModel.from_mdp(mdp, mode="sample", seed=seed, name="H_target")
        h_other = TabularWorldModel.from_mdp(other_mdp, mode="sample", seed=seed + 1, name="H_other")

        q_opt = mdp.make_optimal_q(gamma=gamma)
        q_part = mdp.make_partial_q(gamma=gamma, episodes=18, seed=seed + 200)
        q_rand = mdp.make_random_q(scale=1.0, seed=seed + 300)
        q_other = other_mdp.make_optimal_q(gamma=gamma)

        candidates = [
            CandidateSkill("Q_Optimal", q_opt, h_target),
            CandidateSkill("Q_Partial", q_part, h_target),
            CandidateSkill("Q_Random", q_rand, h_target),
            CandidateSkill("Q_WrongTask", q_other, h_other),
        ]
        if adversarial:
            q_bad_cons = mdp.make_bad_consistent_q(gamma=gamma, margin=2.0)
            q_overopt = mdp.make_overoptimistic_q(q_part, bias=50.0)
            candidates.append(CandidateSkill("Q_Bad_Consistent", q_bad_cons, h_target))
            candidates.append(CandidateSkill("Q_Overoptimistic", q_overopt, h_target))

        for m_name in SELECTORS_STANDARD:
            cfg = SelectionConfig(horizon_L=horizon_L, batch_M=3, gamma=gamma, w_M=1.0, beta=1.25)
            sel = build_selector(m_name, cfg, seed=seed * 17 + 3)
            rng = np.random.default_rng(seed * 100 + 7)
            recent: list[Transition] = []
            ep_rets = []
            ep_accs = []
            for _ in range(n_episodes):
                r, acc, _ = _run_episode_with_selector(mdp, candidates, sel, oracle_index=0, rng=rng, recent_transitions=recent)
                ep_rets.append(r)
                ep_accs.append(acc)
            returns_by_method[m_name].append(float(np.mean(ep_rets)))
            accs_by_method[m_name].append(float(np.mean(ep_accs)))

    plot_method_bars(
        returns_by_method,
        ylabel="Mean Episode Return",
        title=f"Tier-1 {'Adversarial' if adversarial else 'Standard'} Static Selection: Return ({n_seeds} seeds)",
        save_path=out_dir / f"{label}_return.png",
        stat_fn="iqm",
    )
    plot_method_bars(
        accs_by_method,
        ylabel="Optimal Policy Selection Accuracy",
        title=f"Tier-1 {'Adversarial' if adversarial else 'Standard'} Static Selection: Accuracy ({n_seeds} seeds)",
        save_path=out_dir / f"{label}_accuracy.png",
        stat_fn="iqm",
    )

    summary = {
        "returns": {m: bootstrap_ci(v, stat_fn="iqm") for m, v in returns_by_method.items()},
        "accuracy": {m: bootstrap_ci(v, stat_fn="iqm") for m, v in accs_by_method.items()},
        "sig_lcb_vs_value_error_ret": paired_significance_test(
            returns_by_method["value_aware_lcb"], returns_by_method["value_error"]
        ),
        "sig_lcb_vs_model_return_ret": paired_significance_test(
            returns_by_method["value_aware_lcb"], returns_by_method["model_return"]
        ),
    }
    return summary


def run_exp2_switching(
    out_dir: Path,
    reward_only_shift: bool,
    gamma: float = 0.95,
    n_seeds: int = 20,
    n_episodes: int = 60,
    switch_every: int = 15,
    horizon_L: int = 20,
) -> dict:
    """Exp 2A (Dynamics+Reward switches) and Exp 2B (Same-Transition Reward-Only switches)."""
    label = "exp2b_reward_switch" if reward_only_shift else "exp2a_dynamics_switch"
    methods = [
        "oracle",
        "naive_td",
        "model_only",
        "sliding_bandit",
        "value_error",
        "value_aware_lcb",
        "value_aware_lcb_decoupled",
    ]
    curves: dict[str, np.ndarray] = {m: np.zeros((n_seeds, n_episodes), dtype=np.float64) for m in methods}
    accs: dict[str, list[float]] = {m: [] for m in methods}

    for seed in range(n_seeds):
        if reward_only_shift:
            # Identical transition dynamics P, only goal & hazard rewards swap!
            m1 = StochasticGridworldMDP(GridworldSpec(goal_pos=(1, 5), hazard_pos=(5, 5), max_steps=50), seed=seed)
            m2 = StochasticGridworldMDP(GridworldSpec(goal_pos=(5, 5), hazard_pos=(1, 5), max_steps=50), seed=seed + 10)
            m3 = StochasticGridworldMDP(GridworldSpec(goal_pos=(1, 1), hazard_pos=(5, 5), max_steps=50), seed=seed + 20)
        else:
            m1 = StochasticGridworldMDP(GridworldSpec(goal_pos=(1, 5), action_perm=(0, 1, 2, 3), max_steps=50), seed=seed)
            m2 = StochasticGridworldMDP(GridworldSpec(goal_pos=(5, 5), action_perm=(2, 3, 0, 1), slip_prob=0.25, max_steps=50), seed=seed + 10)
            m3 = StochasticGridworldMDP(GridworldSpec(goal_pos=(1, 1), action_perm=(1, 2, 3, 0), slip_prob=0.2, max_steps=50), seed=seed + 20)

        mdps = [m1, m2, m3]
        candidates = [
            CandidateSkill(f"Q_Task{i+1}", m.make_optimal_q(gamma), TabularWorldModel.from_mdp(m, name=f"H{i+1}"))
            for i, m in enumerate(mdps)
        ]

        for m_name in methods:
            env = SwitchingTabularEnv(mdps, switch_every_episodes=switch_every)
            is_decoupled = m_name == "value_aware_lcb_decoupled"
            sel_key = "value_aware_lcb" if is_decoupled else m_name
            cfg = SelectionConfig(
                horizon_L=horizon_L,
                batch_M=3,
                gamma=gamma,
                w_M=1.0,
                beta=1.25,
                coupled=not is_decoupled,
            )
            sel = build_selector(sel_key, cfg, seed=seed * 19 + 5)
            rng = np.random.default_rng(seed * 100 + 31)
            recent: list[Transition] = []
            ep_accs = []
            for ep in range(n_episodes):
                oracle_idx = (ep // switch_every) % len(mdps)
                r, acc, _ = _run_episode_with_selector(env, candidates, sel, oracle_index=oracle_idx, rng=rng, recent_transitions=recent)
                curves[m_name][seed, ep] = r
                ep_accs.append(acc)
            accs[m_name].append(float(np.mean(ep_accs)))

    switch_points = list(range(switch_every, n_episodes, switch_every))
    plot_curves_with_ci(
        curves,
        xlabel="Episode",
        ylabel="Episode Return",
        title=f"Tier-1 Non-Stationary ({'Reward-Only' if reward_only_shift else 'Dynamics+Reward'} Shift, {n_seeds} seeds)",
        save_path=out_dir / f"{label}_curves.png",
        switch_episodes=switch_points,
        stat_fn="mean",
    )
    return {
        "mean_return": {m: bootstrap_ci(curves[m].mean(axis=1), stat_fn="iqm") for m in methods},
        "accuracy": {m: bootstrap_ci(accs[m], stat_fn="iqm") for m in methods},
    }


def _build_intermediate_partial_q(mdp: StochasticGridworldMDP, gamma: float, seed: int) -> np.ndarray:
    """Train Q_Partial in 5-episode increments until greedy return lands in [2.0, 5.5] (suboptimal yet helpful)."""
    rng = np.random.default_rng(seed)
    Q = rng.normal(0.0, 0.05, size=(mdp.num_states, mdp.num_actions))
    Q[mdp.done_mask, :] = 0.0
    best_q = Q.copy()
    best_dist = float("inf")

    for chunk in range(20):
        for _ in range(5):
            s = mdp.reset(start_random=True)
            done = False
            while not done:
                a = int(rng.integers(mdp.num_actions)) if rng.random() < 0.3 else int(np.argmax(Q[s]))
                ns, r, done = mdp.step(a)
                term = bool(mdp.done_mask[ns])
                target = r + (0.0 if term else gamma * float(np.max(Q[ns])))
                Q[s, a] += 0.12 * (target - Q[s, a])
                s = ns
        ret = mdp.evaluate_greedy_return(Q, gamma=gamma, n_episodes=15, seed=seed + chunk)
        if 2.0 <= ret <= 5.5:
            return Q.copy()
        dist = abs(ret - 3.75)
        if ret < 7.5 and dist < best_dist:
            best_dist = dist
            best_q = Q.copy()
    return best_q


def run_exp3_bootstrapping(
    out_dir: Path,
    gamma: float = 0.95,
    n_seeds: int = 20,
    n_episodes: int = 100,
    horizon_L: int = 20,
) -> dict:
    """Exp 3: Bootstrapping from Q_Partial to online-learned Q_0 with online-learned H_0."""
    methods = [
        "scratch_q0",
        "fixed_partial",
        "naive_td",
        "value_error_coupled",
        "lcb_coupled_online_h0",
        "lcb_decoupled_hbest",
    ]
    curves: dict[str, np.ndarray] = {m: np.zeros((n_seeds, n_episodes), dtype=np.float64) for m in methods}
    q0_frac_lcb = np.zeros((n_seeds, n_episodes), dtype=np.float64)

    for seed in range(n_seeds):
        mdp = StochasticGridworldMDP(GridworldSpec(max_steps=50), seed=seed)
        h_exact = TabularWorldModel.from_mdp(mdp, mode="sample", seed=seed, name="H_source")
        q_part = _build_intermediate_partial_q(mdp, gamma=gamma, seed=seed + 500)

        for m_name in methods:
            q0_learner = TabularQLearner(mdp.num_states, mdp.num_actions, gamma=gamma, alpha=0.12, seed=seed + 77)
            h0_online = TabularWorldModel(mdp.num_states, mdp.num_actions, mode="sample", seed=seed + 88, name="H0_online")

            coupled = m_name != "lcb_decoupled_hbest"
            cfg = SelectionConfig(horizon_L=horizon_L, batch_M=3, gamma=gamma, w_M=1.0, beta=1.25, coupled=coupled)

            if m_name == "scratch_q0":
                candidates = [CandidateSkill("Q_0", q0_learner.Q, h0_online)]
                sel = build_selector("fixed", cfg, fixed_index=0, label="scratch")
                q0_idx = 0
            elif m_name == "fixed_partial":
                candidates = [CandidateSkill("Q_Partial", q_part, h_exact)]
                sel = build_selector("fixed", cfg, fixed_index=0, label="fixed_partial")
                q0_idx = None
            else:
                candidates = [
                    CandidateSkill("Q_Partial", q_part, h_exact),
                    CandidateSkill("Q_0", q0_learner.Q, h0_online),
                ]
                q0_idx = 1
                sel_key = {
                    "naive_td": "naive_td",
                    "value_error_coupled": "value_error",
                    "lcb_coupled_online_h0": "value_aware_lcb",
                    "lcb_decoupled_hbest": "value_aware_lcb",
                }[m_name]
                sel = build_selector(sel_key, cfg, seed=seed * 23 + 11)

            rng = np.random.default_rng(seed * 100 + 55)
            recent: list[Transition] = []
            for ep in range(n_episodes):
                eps = 0.12 if m_name != "fixed_partial" else 0.02
                # Modified step loop using replay_updates=2 for realistic Q_0 learning pace
                s = mdp.reset()
                done = False
                ep_ret = 0.0
                q0_hits = 0
                steps = 0
                while not done:
                    if len(recent) >= sel.config.batch_M:
                        chosen_idx = sel.select(candidates, recent, oracle_index=q0_idx if q0_idx is not None else 0).selected_index
                    else:
                        chosen_idx = 0  # start with Q_Partial when available
                    if q0_idx is not None and chosen_idx == q0_idx:
                        q0_hits += 1
                    q_chosen = candidates[chosen_idx].q_fn
                    a = int(rng.integers(q_chosen.shape[1])) if rng.random() < eps else int(np.argmax(q_chosen[s]))
                    ns, r, done = mdp.step(a)
                    tr = Transition(state=s, action=a, reward=r, next_state=ns, done=done)
                    recent.append(tr)
                    if len(recent) > 64:
                        recent.pop(0)
                    sel.observe_reward(chosen_idx, r, done)
                    if m_name != "fixed_partial":
                        q0_learner.update(s, a, r, ns, done, replay_updates=2)
                        h0_online.update(s, a, r, ns, done)
                    ep_ret += r
                    s = ns
                    steps += 1
                curves[m_name][seed, ep] = ep_ret
                if m_name == "lcb_coupled_online_h0":
                    q0_frac_lcb[seed, ep] = q0_hits / max(steps, 1)

    plot_bootstrapping_with_switches(
        curves,
        q0_fraction_curve=q0_frac_lcb,
        title=f"Tier-1 Bootstrapping with Online $H_0$ ({n_seeds} seeds)",
        save_path=out_dir / "exp3_bootstrapping.png",
    )

    # Compute JI and LSI relative to scratch_q0
    scratch_mean = curves["scratch_q0"].mean(axis=0)
    p_base_0 = float(np.mean(scratch_mean[:5]))
    p_base_max = float(np.max(scratch_mean))
    threshold = p_base_0 + 0.8 * (p_base_max - p_base_0)
    c_base = time_to_threshold(scratch_mean.tolist(), threshold) or n_episodes

    metrics_out = {}
    for m_name in methods:
        m_curve = curves[m_name].mean(axis=0)
        p_t0 = float(np.mean(m_curve[:5]))
        c_t = time_to_threshold(m_curve.tolist(), threshold) or n_episodes
        metrics_out[m_name] = {
            "final_20ep_return": bootstrap_ci(curves[m_name][:, -20:].mean(axis=1), stat_fn="iqm"),
            "ji": jumpstart_improvement(p_t0, p_base_0, p_base_max),
            "lsi": learning_speed_improvement(c_base, c_t),
            "time_to_threshold": c_t,
        }
    return metrics_out


def run_exp4_sensitivity_heatmap(
    out_dir: Path,
    gamma: float = 0.95,
    n_seeds: int = 12,
) -> dict:
    """Exp 4: 2D Sensitivity over Rollout Horizon L and Model Noise sigma."""
    horizons = [1, 3, 5, 10, 20, 40, 60]
    noises = [0.0, 0.05, 0.15, 0.30, 0.50]

    acc_lcb = np.zeros((len(noises), len(horizons)), dtype=np.float64)
    acc_ve = np.zeros((len(noises), len(horizons)), dtype=np.float64)

    for r_idx, noise in enumerate(noises):
        for c_idx, L in enumerate(horizons):
            lcb_seeds = []
            ve_seeds = []
            for seed in range(n_seeds):
                mdp = StochasticGridworldMDP(GridworldSpec(max_steps=50), seed=seed)
                other_mdp = _make_source_distractor_mdp(seed=seed + 1000)

                h_noisy = TabularWorldModel.from_mdp(
                    mdp, mode="sample", noise_level=noise, reward_noise_std=noise * 2.0, seed=seed
                )
                h_other = TabularWorldModel.from_mdp(other_mdp, mode="sample", seed=seed + 1)

                q_opt = mdp.make_optimal_q(gamma=gamma)
                q_part = mdp.make_partial_q(gamma=gamma, episodes=18, seed=seed + 200)
                q_bad = mdp.make_bad_consistent_q(gamma=gamma, margin=2.0)
                q_other = other_mdp.make_optimal_q(gamma=gamma)

                candidates = [
                    CandidateSkill("Q_Optimal", q_opt, h_noisy),
                    CandidateSkill("Q_Partial", q_part, h_noisy),
                    CandidateSkill("Q_Bad_Consistent", q_bad, h_noisy),
                    CandidateSkill("Q_WrongTask", q_other, h_other),
                ]

                for key, bag in [("value_aware_lcb", lcb_seeds), ("value_error", ve_seeds)]:
                    cfg = SelectionConfig(horizon_L=L, batch_M=3, gamma=gamma, w_M=1.0, beta=1.25)
                    sel = build_selector(key, cfg, seed=seed * 29 + 7)
                    rng = np.random.default_rng(seed * 100 + 9)
                    recent: list[Transition] = []
                    accs = []
                    for _ in range(5):
                        _, acc, _ = _run_episode_with_selector(mdp, candidates, sel, 0, rng, recent)
                        accs.append(acc)
                    bag.append(float(np.mean(accs)))

            acc_lcb[r_idx, c_idx] = float(np.mean(lcb_seeds))
            acc_ve[r_idx, c_idx] = float(np.mean(ve_seeds))

    plot_sensitivity_heatmap(
        horizons,
        noises,
        acc_lcb,
        xlabel="Rollout Horizon $L$",
        ylabel="Model Dynamics Noise $\\sigma$",
        cbar_label="Optimal Selection Accuracy",
        title="Exp 4: LCB Selection Robustness (Horizon $L$ $\\times$ Model Noise $\\sigma$)",
        save_path=out_dir / "exp4_heatmap_lcb.png",
    )
    plot_sensitivity_heatmap(
        horizons,
        noises,
        acc_ve,
        xlabel="Rollout Horizon $L$",
        ylabel="Model Dynamics Noise $\\sigma$",
        cbar_label="Optimal Selection Accuracy",
        title="Exp 4: Fixed Value-Error Selection (Horizon $L$ $\\times$ Model Noise $\\sigma$)",
        save_path=out_dir / "exp4_heatmap_value_error.png",
    )
    return {
        "horizons": horizons,
        "noises": noises,
        "acc_lcb": acc_lcb.tolist(),
        "acc_value_error": acc_ve.tolist(),
    }


def run_exp5_scalability(
    out_dir: Path,
    gamma: float = 0.95,
    n_seeds: int = 20,
    horizon_L: int = 20,
) -> dict:
    """Exp 5: Practical scalability across library sizes N in {4, 10, 20, 50} (Straka #10 / Novotny Q6)."""
    lib_sizes = [4, 10, 20, 50]
    methods = ["value_aware_lcb", "two_stage_lcb", "value_error", "bpr"]
    out: dict[str, dict[str, list]] = {
        m: {"acc": [], "acc_ci": [], "ret": [], "rollouts_per_dec": [], "ms_per_dec": []}
        for m in methods
    }

    for N in lib_sizes:
        per_m: dict[str, dict[str, list[float]]] = {
            m: {"acc": [], "ret": [], "rpd": [], "ms": []} for m in methods
        }
        for seed in range(n_seeds):
            mdp = StochasticGridworldMDP(GridworldSpec(max_steps=50), seed=seed)
            h_exact = TabularWorldModel.from_mdp(mdp, mode="sample", seed=seed)
            q_opt = mdp.make_optimal_q(gamma=gamma)
            q_part = mdp.make_partial_q(gamma=gamma, episodes=18, seed=seed + 200)
            q_bad = mdp.make_bad_consistent_q(gamma=gamma, margin=2.0)

            candidates: list[CandidateSkill] = [
                CandidateSkill("Q_Optimal", q_opt, h_exact),
                CandidateSkill("Q_Partial", q_part, h_exact),
                CandidateSkill("Q_Bad_Consistent", q_bad, h_exact),
            ]
            # Fill remaining N-3 slots with distinct-dynamics distractors
            for d_i in range(N - 3):
                perm = (
                    (2, 3, 0, 1) if (d_i % 3 == 0) else ((1, 2, 3, 0) if (d_i % 3 == 1) else (3, 0, 1, 2))
                )
                d_spec = GridworldSpec(
                    start_pos=(1, 1),
                    goal_pos=(5, 5) if (d_i % 2 == 0) else (5, 1),
                    hazard_pos=(1, 5),
                    slip_prob=float(np.clip(0.10 + 0.05 * (d_i % 6), 0.05, 0.45)),
                    action_perm=perm,
                    max_steps=50,
                )
                d_mdp = StochasticGridworldMDP(spec=d_spec, seed=seed * 100 + d_i + 1000)
                d_h = TabularWorldModel.from_mdp(d_mdp, mode="sample", seed=seed * 100 + d_i + 1000)
                d_q = d_mdp.make_optimal_q(gamma=gamma)
                candidates.append(CandidateSkill(f"Q_Dist{d_i}", d_q, d_h))

            for m in methods:
                cfg = SelectionConfig(
                    horizon_L=horizon_L,
                    batch_M=3,
                    gamma=gamma,
                    w_M=1.0,
                    beta=1.25,
                    top_k_filter=3,
                    bandit_window=50,
                )
                sel = build_selector(m, cfg, seed=seed * 31 + 11)
                rng = np.random.default_rng(seed * 1000 + N)
                recent: list[Transition] = []
                accs, rets = [], []
                n_dec = 0
                t_dec = 0.0
                for _ in range(5):
                    s = mdp.reset()
                    done = False
                    ep_r, hits, steps = 0.0, 0, 0
                    while not done:
                        if len(recent) >= cfg.batch_M:
                            t0 = time.perf_counter()
                            res = sel.select(candidates, recent, oracle_index=0)
                            t_dec += time.perf_counter() - t0
                            n_dec += 1
                            idx = res.selected_index
                        else:
                            idx = int(rng.integers(len(candidates)))
                        if idx == 0:
                            hits += 1
                        a = int(rng.integers(4)) if rng.random() < 0.02 else int(np.argmax(candidates[idx].q_fn[s]))
                        ns, r, done = mdp.step(a)
                        recent.append(Transition(s, a, r, ns, done))
                        if len(recent) > 64:
                            recent.pop(0)
                        sel.observe_reward(idx, r, done)
                        ep_r += r
                        s = ns
                        steps += 1
                    accs.append(hits / max(steps, 1))
                    rets.append(ep_r)

                if m == "two_stage_lcb":
                    rpd = float(sel.rollouts_executed) / max(n_dec, 1)
                elif m == "bpr":
                    rpd = 0.0
                else:
                    rpd = float(N)
                per_m[m]["acc"].append(float(np.mean(accs)))
                per_m[m]["ret"].append(float(np.mean(rets)))
                per_m[m]["rpd"].append(rpd)
                per_m[m]["ms"].append((t_dec * 1000.0) / max(n_dec, 1))

        for m in methods:
            acc_ci = bootstrap_ci(per_m[m]["acc"], stat_fn="mean")
            out[m]["acc"].append(acc_ci["estimate"])
            out[m]["acc_ci"].append([acc_ci["ci_low"], acc_ci["ci_high"]])
            out[m]["ret"].append(float(np.mean(per_m[m]["ret"])))
            out[m]["rollouts_per_dec"].append(float(np.mean(per_m[m]["rpd"])))
            out[m]["ms_per_dec"].append(float(np.mean(per_m[m]["ms"])))

    # 2-panel scalability plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))
    xs = np.asarray(lib_sizes)
    style = {
        "value_aware_lcb": ("#1f77b4", "o", "-", "Full Value-Aware LCB O(N·L)"),
        "two_stage_lcb": ("#2ca02c", "s", "-", "Two-Stage LCB O(N+K·L), K=3"),
        "value_error": ("#d62728", "^", "--", "Paper Value-Error O(N·L)"),
        "bpr": ("#9467bd", "d", ":", "BPR (Rosman 2016)"),
    }
    for m in methods:
        col, mk, ls, lbl = style[m]
        ys = np.asarray(out[m]["acc"])
        lo = np.asarray([c[0] for c in out[m]["acc_ci"]])
        hi = np.asarray([c[1] for c in out[m]["acc_ci"]])
        ax1.plot(xs, ys, marker=mk, ls=ls, color=col, lw=2.0, label=lbl)
        ax1.fill_between(xs, lo, hi, color=col, alpha=0.14)
        ax2.plot(xs, out[m]["rollouts_per_dec"], marker=mk, ls=ls, color=col, lw=2.0, label=lbl)

    ax1.set_xlabel("Library Size $N$")
    ax1.set_ylabel("Optimal Selection Accuracy")
    ax1.set_title("Exp 5a: Accuracy vs. Library Size $N$")
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Library Size $N$")
    ax2.set_ylabel("Avg. L-Step Rollouts per Decision")
    ax2.set_title("Exp 5b: Practical Compute Scaling ($K=3$ Pre-Filter)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "exp5_scalability_N.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"lib_sizes": lib_sizes, "methods": out}


def run_exp6_cross_task_transfer(
    out_dir: Path,
    gamma: float = 0.95,
    n_seeds: int = 20,
    horizon_L: int = 20,
    n_episodes: int = 60,
) -> dict:
    """Exp 6: Shifted-Goal Bridge Transfer with NO optimal policy in library (Novotny #5 + Pevny SF+GPI/JSRL/BPR)."""
    target_spec = GridworldSpec(
        start_pos=(5, 1),
        goal_pos=(1, 5),
        hazard_pos=(3, 5),
        slip_prob=0.15,
        step_penalty=-0.1,
        max_steps=50,
    )
    src1_spec = GridworldSpec(
        start_pos=(5, 1),
        goal_pos=(1, 4),
        hazard_pos=(3, 5),
        slip_prob=0.15,
        step_penalty=-0.1,
        max_steps=50,
    )  # shifted goal (1,4) -> strictly suboptimal on target (1,5), strong bridge into top-right room!
    src2_spec = GridworldSpec(
        start_pos=(5, 1),
        goal_pos=(5, 5),
        hazard_pos=(3, 5),
        slip_prob=0.25,
        action_perm=(2, 3, 0, 1),
        step_penalty=-0.1,
        max_steps=50,
    )
    src3_spec = GridworldSpec(
        start_pos=(1, 1),
        goal_pos=(5, 1),
        hazard_pos=(1, 5),
        slip_prob=0.25,
        action_perm=(1, 2, 3, 0),
        step_penalty=-0.1,
        max_steps=50,
    )

    methods = [
        "value_aware_lcb",
        "two_stage_lcb",
        "value_error",
        "model_only",
        "bpr",
        "jsrl",
        "sf_gpi",
        "q_scratch_only",
        "best_static_source",
    ]
    curves: dict[str, np.ndarray] = {m: np.zeros((n_seeds, n_episodes), dtype=np.float64) for m in methods}

    for seed in range(n_seeds):
        s1_mdp = StochasticGridworldMDP(src1_spec, seed=seed + 10)
        s2_mdp = StochasticGridworldMDP(src2_spec, seed=seed + 20)
        s3_mdp = StochasticGridworldMDP(src3_spec, seed=seed + 30)

        q_s1, h_s1 = s1_mdp.make_optimal_q(gamma=gamma), TabularWorldModel.from_mdp(s1_mdp, mode="sample", seed=seed + 10)
        q_s2, h_s2 = s2_mdp.make_optimal_q(gamma=gamma), TabularWorldModel.from_mdp(s2_mdp, mode="sample", seed=seed + 20)
        q_s3, h_s3 = s3_mdp.make_optimal_q(gamma=gamma), TabularWorldModel.from_mdp(s3_mdp, mode="sample", seed=seed + 30)
        src_qs = [q_s1, q_s2, q_s3]

        for m in methods:
            rng = np.random.default_rng(seed * 200 + 7)
            env = StochasticGridworldMDP(target_spec, seed=seed * 50 + 3)

            if m == "best_static_source":
                for ep in range(n_episodes):
                    s = env.reset()
                    done, ret = False, 0.0
                    while not done:
                        a = int(rng.integers(4)) if rng.random() < 0.02 else int(np.argmax(q_s1[s]))
                        s, r, done = env.step(a)
                        ret += r
                    curves[m][seed, ep] = ret
                continue

            if m == "sf_gpi":
                sf = TabularSFGPI([s1_mdp, s2_mdp, s3_mdp], src_qs, gamma=gamma, ridge_lam=0.5)
                for ep in range(n_episodes):
                    s = env.reset()
                    done, ret = False, 0.0
                    while not done:
                        q_g = sf.q_gpi()
                        a = int(rng.integers(4)) if rng.random() < 0.05 else int(np.argmax(q_g[s]))
                        ns, r, done = env.step(a)
                        sf.update(ns, r)
                        ret += r
                        s = ns
                    curves[m][seed, ep] = ret
                continue

            q0 = TabularQLearner(env.num_states, env.num_actions, gamma=gamma, alpha=0.15, seed=seed)
            h0 = TabularWorldModel(
                env.num_states,
                env.num_actions,
                mode="sample",
                seed=seed + 88,
                name="H0_online",
                prior_alpha=0.01,
            )

            if m == "q_scratch_only":
                for ep in range(n_episodes):
                    eps = max(0.03, 0.25 * (1.0 - ep / (0.7 * n_episodes)))
                    s = env.reset()
                    done, ret = False, 0.0
                    while not done:
                        a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(q0.Q[s]))
                        ns, r, done = env.step(a)
                        q0.update(s, a, r, ns, done, replay_updates=8)
                        ret += r
                        s = ns
                    curves[m][seed, ep] = ret
                continue

            candidates = [
                CandidateSkill("Q_Src_Goal14", q_s1, h_s1),
                CandidateSkill("Q_WrongDyn1", q_s2, h_s2),
                CandidateSkill("Q_WrongDyn2", q_s3, h_s3),
                CandidateSkill("Q_Scratch", q0.Q, h0),
            ]
            cfg = SelectionConfig(
                horizon_L=horizon_L,
                batch_M=5,
                gamma=gamma,
                w_M=1.5,
                beta=1.25,
                top_k_filter=2,
                bandit_window=50,
                jsrl_init_horizon=12,
                jsrl_horizon_step=3,
                jsrl_eval_episodes=5,
            )
            if m == "jsrl":
                sel = build_selector("jsrl", cfg, seed=seed, guide_index=0, explore_index=3)
            else:
                sel = build_selector(m, cfg, seed=seed)

            recent: list[Transition] = []
            for ep in range(n_episodes):
                eps = max(0.03, 0.25 * (1.0 - ep / (0.7 * n_episodes)))
                ep_r, _, _ = _run_episode_with_selector(
                    env, candidates, sel, 3, rng, recent, epsilon=eps, q0_learner=q0, h0_model=h0, q0_index=3
                )
                curves[m][seed, ep] = ep_r

    summary_m: dict[str, dict] = {}
    for m in methods:
        ci_first = bootstrap_ci(curves[m][:, :10].mean(axis=1), stat_fn="mean")
        ci_all = bootstrap_ci(curves[m].mean(axis=1), stat_fn="mean")
        ci_end = bootstrap_ci(curves[m][:, -10:].mean(axis=1), stat_fn="mean")
        summary_m[m] = {"first10": ci_first, "overall": ci_all, "final10": ci_end}

    plot_curves_with_ci(
        curves,
        xlabel="Episode",
        ylabel="Episode Return",
        title="Exp 6: Cross-Task Shifted-Goal Transfer (No $Q^*$ in Library; $(1,4) \\to (1,5)$)",
        save_path=out_dir / "exp6_cross_task_transfer.png",
    )
    return {"methods": summary_m}


def _write_tier1_markdown(summary: dict, out_path: Path) -> None:
    lines = ["# Tier-1 Exact-DP Verification Report (20 Seeds)", ""]

    def _add_bar_table(title: str, block: dict) -> None:
        lines.append(f"## {title}")
        lines.append("| Method | Accuracy IQM [95% CI] | Return IQM [95% CI] |")
        lines.append("|---|---:|---:|")
        accs = block.get("accuracy", {})
        rets = block.get("returns", block.get("mean_return", {}))
        for m in accs:
            a = accs[m] if isinstance(accs[m], dict) else bootstrap_ci(accs[m], stat_fn="mean")
            r = rets[m] if isinstance(rets[m], dict) else bootstrap_ci(rets[m], stat_fn="mean")
            lines.append(
                f"| `{m}` | {a['estimate']:.3f} [{a['ci_low']:.3f}, {a['ci_high']:.3f}] | "
                f"{r['estimate']:.2f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}] |"
            )
        lines.append("")

    for key, title in [
        ("exp1a_standard", "Exp 1A — Standard Static Selection"),
        ("exp1b_adversarial", "Exp 1B — Adversarial Static Selection (`Q_Bad_Consistent` + `Q_Overoptimistic`)"),
        ("exp2a_dynamics_switch", "Exp 2A — Non-Stationary Dynamics+Reward Switch"),
        ("exp2b_reward_switch", "Exp 2B — Non-Stationary Reward-Only Switch"),
    ]:
        if key in summary:
            _add_bar_table(title, summary[key])

    if "exp5_scalability" in summary:
        s5 = summary["exp5_scalability"]
        lines.append("## Exp 5 — Practical Scalability (`N` in `{4, 10, 20, 50}`, `two_stage_lcb` `K=3`)")
        lines.append("| Method | N | Accuracy [95% CI] | Avg Rollouts/Dec | Decision ms |")
        lines.append("|---|---:|---:|---:|---:|")
        for m, md in s5["methods"].items():
            for i, N in enumerate(s5["lib_sizes"]):
                lo, hi = md["acc_ci"][i]
                lines.append(
                    f"| `{m}` | {N} | {md['acc'][i]:.3f} [{lo:.3f}, {hi:.3f}] | "
                    f"{md['rollouts_per_dec'][i]:.2f} | {md['ms_per_dec'][i]:.3f} |"
                )
        lines.append("")

    if "exp6_cross_task_transfer" in summary:
        s6 = summary["exp6_cross_task_transfer"]["methods"]
        lines.append("## Exp 6 — Cross-Task Shifted-Goal Transfer (NO Optimal Skill in Library; $(1,4) \\to (1,5)$)")
        lines.append("| Method | First-10 Jumpstart [95% CI] | Overall Return [95% CI] | Final-10 Overtake [95% CI] |")
        lines.append("|---|---:|---:|---:|")
        for m, d in s6.items():
            fr = d.get("first10")
            ov, fn = d["overall"], d["final10"]
            fr_str = f"{fr['estimate']:.2f} [{fr['ci_low']:.2f}, {fr['ci_high']:.2f}]" if fr else "n/a"
            lines.append(
                f"| `{m}` | {fr_str} | "
                f"{ov['estimate']:.2f} [{ov['ci_low']:.2f}, {ov['ci_high']:.2f}] | "
                f"{fn['estimate']:.2f} [{fn['ci_low']:.2f}, {fn['ci_high']:.2f}] |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-1 Exact Ground-Truth MDP Verification")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--horizon-L", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--out-dir", type=str, default="runs/tier1_verification")
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        help="Comma-separated subset of {exp0,exp1a,exp1b,exp2a,exp2b,exp3,exp4,exp5,exp6} or 'all'",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    summary: dict = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    want = {x.strip().lower() for x in args.only.split(",")}
    run_all = "all" in want

    print(f"[Tier 1] Running Verification Suite (seeds={args.seeds}, L={args.horizon_L}, only={args.only})...", flush=True)
    if run_all or "exp0" in want:
        summary["exp0_theorem1"] = verify_theorem1(out_dir, gamma=args.gamma, n_seeds=args.seeds)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 0 (Theorem 1) done.", flush=True)
    if run_all or "exp1a" in want:
        summary["exp1a_standard"] = run_exp1_static(out_dir, adversarial=False, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 1A (Standard Static) done.", flush=True)
    if run_all or "exp1b" in want:
        summary["exp1b_adversarial"] = run_exp1_static(out_dir, adversarial=True, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 1B (Adversarial Static) done.", flush=True)
    if run_all or "exp2a" in want:
        summary["exp2a_dynamics_switch"] = run_exp2_switching(out_dir, reward_only_shift=False, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 2A (Dynamics+Reward Switch) done.", flush=True)
    if run_all or "exp2b" in want:
        summary["exp2b_reward_switch"] = run_exp2_switching(out_dir, reward_only_shift=True, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 2B (Reward-Only Switch) done.", flush=True)
    if run_all or "exp3" in want:
        summary["exp3_bootstrapping"] = run_exp3_bootstrapping(out_dir, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 3 (Bootstrapping w/ Online H0) done.", flush=True)
    if run_all or "exp4" in want:
        summary["exp4_sensitivity"] = run_exp4_sensitivity_heatmap(out_dir, gamma=args.gamma, n_seeds=min(args.seeds, 12))
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 4 (Sensitivity Heatmap) done.", flush=True)
    if run_all or "exp5" in want:
        summary["exp5_scalability"] = run_exp5_scalability(out_dir, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 5 (Scalability N=4..50) done.", flush=True)
    if run_all or "exp6" in want:
        summary["exp6_cross_task_transfer"] = run_exp6_cross_task_transfer(out_dir, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[Tier 1] Exp 6 (Cross-Task Transfer, no Q* in library) done.", flush=True)

    _write_tier1_markdown(summary, out_dir / "tier1_report.md")
    print(f"[Tier 1] Done! Summary saved to {summary_path} and {out_dir / 'tier1_report.md'}")


if __name__ == "__main__":
    main()
