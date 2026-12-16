"""Mathematical unit tests verifying corrected Theorem 1, telescoping, masking, and counterexamples."""

import numpy as np
import pytest

from n_to_1.envs.tabular_mdp import StochasticGridworldMDP
from n_to_1.selection.criteria import build_selector
from n_to_1.selection.rollout_engine import evaluate_candidates_tabular
from n_to_1.types import CandidateSkill, SelectionConfig, Transition
from n_to_1.world_models.tabular_model import TabularWorldModel


def test_theorem1_matches_q_pi_not_q_star() -> None:
    mdp = StochasticGridworldMDP(seed=42)
    gamma = 0.95
    q_partial = mdp.make_partial_q(gamma=gamma, episodes=15, seed=7)
    exact = mdp.compute_exact_errors(q_partial, gamma=gamma)

    s0 = mdp.pos_to_state(mdp.spec.start_pos)
    a_greed = int(np.argmax(q_partial[s0]))

    # Exact L-step expectation under pi_Q converges to Q - Q^{pi_Q}, NOT Q - Q*
    delta_l120 = mdp.exact_l_step_expected_value_error(q_partial, s0, L=120, gamma=gamma)
    true_delta_pi = float(exact["delta_pi"][s0, a_greed])
    true_delta_star = float(exact["delta_star"][s0, a_greed])

    assert abs(delta_l120 - true_delta_pi) < 1e-2
    assert abs(true_delta_pi - true_delta_star) > 0.2
    assert abs(delta_l120 - true_delta_star) > 0.2


def test_telescoping_identity_across_arbitrary_horizons() -> None:
    mdp = StochasticGridworldMDP(seed=3)
    h_model = TabularWorldModel.from_mdp(mdp, mode="sample", seed=11)
    q_partial = mdp.make_partial_q(gamma=0.95, episodes=20, seed=5)
    s0 = mdp.pos_to_state(mdp.spec.start_pos)
    tr = Transition(state=s0, action=0, reward=-0.1, next_state=s0, done=False)

    for L in (1, 5, 20, 45, 80):
        cfg = SelectionConfig(horizon_L=L, batch_M=1, gamma=0.95, error_mode="signed_abs")
        diags, _ = evaluate_candidates_tabular([CandidateSkill("Q_p", q_partial, h_model)], [tr], cfg)
        d = diags[0]
        # Exact telescoping: delta_signed == q_val - g_boot
        assert abs(d.delta_signed_mean - (d.q_val - d.g_boot)) < 1e-10


def test_truncation_scaling_constant_shift() -> None:
    mdp = StochasticGridworldMDP(seed=0)
    # Deterministic rollout model with zero slip so trajectory never hits goal in L=15 from start
    spec = mdp.spec
    spec_det = type(spec)(slip_prob=0.0, max_steps=200)
    det_mdp = StochasticGridworldMDP(spec_det, seed=0)
    h_det = TabularWorldModel.from_mdp(det_mdp, mode="argmax", seed=0)
    q_opt = det_mdp.make_optimal_q(gamma=0.95)
    bias = 25.0
    q_shifted = det_mdp.make_overoptimistic_q(q_opt, bias=bias)

    s0 = det_mdp.pos_to_state(det_mdp.spec.start_pos)
    tr = Transition(state=s0, action=0, reward=-0.1, next_state=s0, done=False)
    # Use short L=3 so rollout does not reach terminal goal
    L = 3
    gamma = 0.95
    cfg = SelectionConfig(horizon_L=L, batch_M=1, gamma=gamma, error_mode="signed_abs")
    diags, _ = evaluate_candidates_tabular([CandidateSkill("Q_shift", q_shifted, h_det)], [tr], cfg)
    d = diags[0]

    assert pytest.approx(d.trunc_denom_mean, abs=1e-7) == (1.0 - gamma**L)
    assert pytest.approx(d.delta_raw, abs=1e-6) == bias * (1.0 - gamma**L)
    assert pytest.approx(d.delta_corrected, abs=1e-5) == bias


def test_terminal_masking_resets_bootstrap() -> None:
    mdp = StochasticGridworldMDP(seed=0)
    h_det = TabularWorldModel.from_mdp(mdp, mode="argmax", seed=0)
    q_opt = mdp.make_optimal_q(gamma=0.95)
    # State adjacent to goal (1, 5) is (1, 4), action RIGHT=1 enters terminal goal
    s_adj = mdp.pos_to_state((1, 4))
    goal_s = mdp.pos_to_state((1, 5))
    tr = Transition(state=s_adj, action=1, reward=10.0, next_state=goal_s, done=True)

    # With rollout_start='s_next', done transition yields alive0 = 0
    cfg_next = SelectionConfig(horizon_L=10, batch_M=1, gamma=0.95, rollout_start="s_next")
    diags_next, _ = evaluate_candidates_tabular([CandidateSkill("Q_opt", q_opt, h_det)], [tr], cfg_next)
    assert diags_next[0].q_val == 0.0
    assert diags_next[0].g_boot == 0.0
    assert diags_next[0].trunc_denom_mean == 1.0


def test_bad_consistent_fools_value_error_but_not_lcb() -> None:
    mdp = StochasticGridworldMDP(seed=1)
    gamma = 0.95
    h_exact = TabularWorldModel.from_mdp(mdp, mode="sample", seed=1)
    q_opt = mdp.make_optimal_q(gamma=gamma)
    # Slightly noisy optimal Q so its delta is tiny > 0
    q_near_opt = q_opt + np.random.default_rng(0).normal(0.0, 0.05, size=q_opt.shape)
    q_near_opt[mdp.done_mask, :] = 0.0
    q_bad_cons = mdp.make_bad_consistent_q(gamma=gamma, margin=2.0)
    q_overopt = mdp.make_overoptimistic_q(q_near_opt, bias=60.0)

    # Exact greedy Bellman error of Q_Bad_Consistent is zero at every state
    bell_err = mdp.bellman_pi_error(q_bad_cons, gamma=gamma)
    pi_bad = np.argmax(q_bad_cons, axis=1)
    greedy_bell_err = bell_err[np.arange(mdp.num_states), pi_bad]
    assert np.max(np.abs(greedy_bell_err)) < 1e-10

    s0 = mdp.pos_to_state(mdp.spec.start_pos)
    tr = Transition(state=s0, action=0, reward=-0.1, next_state=s0, done=False)
    candidates = [
        CandidateSkill("Q_NearOpt", q_near_opt, h_exact),
        CandidateSkill("Q_Bad_Consistent", q_bad_cons, h_exact),
        CandidateSkill("Q_Overoptimistic", q_overopt, h_exact),
    ]

    cfg = SelectionConfig(horizon_L=20, batch_M=1, gamma=gamma, w_M=0.5, beta=1.25)
    ve_res = build_selector("value_error", cfg).select(candidates, [tr])
    ret_res = build_selector("model_return", cfg).select(candidates, [tr])
    lcb_res = build_selector("value_aware_lcb", cfg).select(candidates, [tr])

    # ValueError fails on Q_Bad_Consistent (index 1)
    assert ve_res.selected_index == 1
    # LCB selects Q_NearOpt (index 0), rejecting both Q_Bad_Consistent and Q_Overoptimistic
    assert lcb_res.selected_index == 0
    # ModelReturn also avoids Q_Bad_Consistent
    assert ret_res.selected_index != 1


def test_coupled_lcb_resists_cross_task_q_scale_hacking() -> None:
    """Strictly coupled (Q_i, H_i) LCB must reject a wrong-dynamics skill with 10x larger Q-values."""
    from n_to_1.envs.tabular_mdp import GridworldSpec

    gamma = 0.95
    m1 = StochasticGridworldMDP(GridworldSpec(goal_reward=10.0, slip_prob=0.1), seed=0)
    m2 = StochasticGridworldMDP(
        GridworldSpec(goal_reward=100.0, action_perm=(2, 3, 0, 1), slip_prob=0.1), seed=1
    )

    h1 = TabularWorldModel.from_mdp(m1, mode="sample", seed=0, name="H1")
    h2 = TabularWorldModel.from_mdp(m2, mode="sample", seed=1, name="H2")
    q1 = m1.make_optimal_q(gamma=gamma)
    q2 = m2.make_optimal_q(gamma=gamma)

    # Real transition from target m1 taking RIGHT=1 from start (5, 1) -> (5, 2)
    s0 = m1.pos_to_state(m1.spec.start_pos)
    ns = m1.pos_to_state((5, 2))
    tr = Transition(state=s0, action=1, reward=-0.1, next_state=ns, done=False)

    candidates = [
        CandidateSkill("Q1_Target", q1, h1),
        CandidateSkill("Q2_HighScaleDistractor", q2, h2),
    ]
    cfg = SelectionConfig(
        horizon_L=20, batch_M=1, gamma=gamma, w_M=1.0, beta=1.25, coupled=True, scale_model_penalty=True
    )
    res = build_selector("value_aware_lcb", cfg).select(candidates, [tr])
    assert res.selected_index == 0
