"""Tier-1 Exact Ground-Truth MDP Verification Suite (runs in minutes, 20+ seeds)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    "value_error",
    "model_return",
    "value_aware_lcb",
]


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-1 Exact Ground-Truth MDP Verification")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--horizon-L", type=int, default=20)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--out-dir", type=str, default="runs/tier1_verification")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Tier 1] Running Verification Suite ({args.seeds} seeds, L={args.horizon_L})...", flush=True)
    exp0 = verify_theorem1(out_dir, gamma=args.gamma, n_seeds=args.seeds)
    print("[Tier 1] Exp 0 (Theorem 1) done.", flush=True)
    exp1a = run_exp1_static(out_dir, adversarial=False, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
    print("[Tier 1] Exp 1A (Standard Static) done.", flush=True)
    exp1b = run_exp1_static(out_dir, adversarial=True, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
    print("[Tier 1] Exp 1B (Adversarial Static) done.", flush=True)
    exp2a = run_exp2_switching(out_dir, reward_only_shift=False, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
    print("[Tier 1] Exp 2A (Dynamics+Reward Switch) done.", flush=True)
    exp2b = run_exp2_switching(out_dir, reward_only_shift=True, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
    print("[Tier 1] Exp 2B (Reward-Only Switch) done.", flush=True)
    exp3 = run_exp3_bootstrapping(out_dir, gamma=args.gamma, n_seeds=args.seeds, horizon_L=args.horizon_L)
    print("[Tier 1] Exp 3 (Bootstrapping w/ Online H0) done.", flush=True)
    exp4 = run_exp4_sensitivity_heatmap(out_dir, gamma=args.gamma, n_seeds=min(args.seeds, 12))
    print("[Tier 1] Exp 4 (Sensitivity Heatmap) done.", flush=True)

    summary = {
        "exp0_theorem1": exp0,
        "exp1a_standard": exp1a,
        "exp1b_adversarial": exp1b,
        "exp2a_dynamics_switch": exp2a,
        "exp2b_reward_switch": exp2b,
        "exp3_bootstrapping": exp3,
        "exp4_sensitivity": exp4,
    }

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Tier 1] Done! Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
