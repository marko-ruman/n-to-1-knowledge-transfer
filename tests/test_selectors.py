"""Unit tests for all 8 selectors across coupled/decoupled modes and arbitrary horizons."""

import numpy as np

from n_to_1.envs.tabular_mdp import StochasticGridworldMDP
from n_to_1.selection.criteria import build_selector
from n_to_1.types import CandidateSkill, SelectionConfig, Transition
from n_to_1.world_models.tabular_model import TabularWorldModel


def test_all_eight_selectors_and_horizons() -> None:
    mdp = StochasticGridworldMDP(seed=0)
    h_exact = TabularWorldModel.from_mdp(mdp, mode="sample", seed=0)
    h_noisy = TabularWorldModel.from_mdp(mdp, mode="sample", noise_level=0.4, seed=1)

    q_opt = mdp.make_optimal_q(gamma=0.95)
    q_rand = mdp.make_random_q(seed=2)
    candidates = [
        CandidateSkill("Q_Opt", q_opt, h_exact),
        CandidateSkill("Q_Rand", q_rand, h_noisy),
    ]

    s0 = mdp.pos_to_state(mdp.spec.start_pos)
    ns, r, done = mdp.step(1)
    transitions = [
        Transition(state=s0, action=1, reward=r, next_state=ns, done=done),
        Transition(state=s0, action=0, reward=-0.1, next_state=s0, done=False),
        Transition(state=s0, action=2, reward=-0.1, next_state=s0, done=False),
    ]

    selector_names = [
        "naive_td",
        "model_only",
        "sliding_bandit",
        "value_error",
        "model_return",
        "value_aware_lcb",
        "oracle",
        "fixed",
    ]
    for L in (1, 5, 20, 60):
        for coupled in (True, False):
            cfg = SelectionConfig(horizon_L=L, batch_M=3, gamma=0.95, coupled=coupled, select_every_k=2)
            for name in selector_names:
                sel = build_selector(name, cfg)
                sel.observe_reward(0, 1.0, False)
                sel.observe_reward(1, -1.0, False)
                res = sel.select(candidates, transitions, oracle_index=0)
                assert res.selected_index in (0, 1)
                assert len(res.diagnostics) == 2
                # Verify select_every_k caching on second call
                res2 = sel.select(candidates, transitions, oracle_index=0)
                assert res2 is res


def test_random_tie_breaking_on_identical_models() -> None:
    mdp = StochasticGridworldMDP(seed=0)
    h_exact = TabularWorldModel.from_mdp(mdp, mode="sample", seed=0)
    q_opt = mdp.make_optimal_q(gamma=0.95)
    q_rand = mdp.make_random_q(seed=2)
    # Both share identical h_exact, so ModelErrorOnlySelector has exact tie!
    candidates = [
        CandidateSkill("Q_Opt", q_opt, h_exact),
        CandidateSkill("Q_Rand", q_rand, h_exact),
    ]
    s0 = mdp.pos_to_state(mdp.spec.start_pos)
    ns, r, done = mdp.step(1)
    tr = Transition(state=s0, action=1, reward=r, next_state=ns, done=done)

    cfg = SelectionConfig(horizon_L=5, batch_M=1, gamma=0.95)
    picks = set()
    for seed in range(20):
        sel = build_selector("model_only", cfg, seed=seed)
        res = sel.select(candidates, [tr])
        picks.add(res.selected_index)
    assert picks == {0, 1}


def test_sliding_bandit_expires_stale_arms_globally() -> None:
    """Global SW-UCB must expire unpulled arms after bandit_window steps so it re-explores."""
    candidates = [
        CandidateSkill("Arm0", None, None),
        CandidateSkill("Arm1", None, None),
        CandidateSkill("Arm2", None, None),
    ]
    cfg = SelectionConfig(horizon_L=1, batch_M=1, bandit_window=10, bandit_c=1.0)
    sel = build_selector("sliding_bandit", cfg, seed=0)

    # Previously Arm1 and Arm2 performed poorly, then Arm0 was pulled 10 consecutive times.
    sel.observe_reward(1, -1.0)
    sel.observe_reward(2, -1.0)
    for _ in range(10):
        sel.observe_reward(0, 0.0)

    # Arm1 and Arm2 must have expired from the global window and be marked inf for re-exploration.
    res = sel.select(candidates, [], force=True)
    assert res.selected_index in (1, 2)
    assert np.isinf(res.diagnostics[res.selected_index].score)

    # After observing a strong reward on Arm1 and a weak one on Arm2 within the window,
    # Arm1 should remain preferred over stale-free Arm0 once all are populated.
    for _ in range(4):
        sel.observe_reward(1, 1.0)
    for _ in range(4):
        sel.observe_reward(2, -1.0)
    sel.observe_reward(0, 0.0)
    res2 = sel.select(candidates, [], force=True)
    assert res2.selected_index == 1
