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


def test_two_stage_bpr_and_jsrl_selectors() -> None:
    mdp = StochasticGridworldMDP(seed=0)
    wrong_mdp = StochasticGridworldMDP(seed=5)
    h_exact = TabularWorldModel.from_mdp(mdp, mode="sample", seed=0)
    h_wrong = TabularWorldModel.from_mdp(mdp, mode="sample", noise_level=0.7, reward_noise_std=2.0, seed=9)
    q_opt = mdp.make_optimal_q(gamma=0.95)
    q_part = mdp.make_partial_q(gamma=0.95, episodes=5, seed=1)
    q_wrong = wrong_mdp.make_random_q(seed=3)

    s0 = mdp.pos_to_state(mdp.spec.start_pos)
    ns, r, done = mdp.step(1)
    trs = [Transition(s0, 1, r, ns, done), Transition(s0, 0, -0.1, s0, False), Transition(s0, 2, -0.1, s0, False)]

    # 1) Two-Stage LCB prunes wrong model, preserves exact ties on h_exact, tracks rollout savings
    cands = [
        CandidateSkill("Q_Opt", q_opt, h_exact),
        CandidateSkill("Q_Part", q_part, h_exact),
        CandidateSkill("Q_Wrong1", q_wrong, h_wrong),
        CandidateSkill("Q_Wrong2", q_wrong, h_wrong),
    ]
    cfg = SelectionConfig(horizon_L=10, batch_M=3, gamma=0.95, w_M=2.0, top_k_filter=2)
    ts = build_selector("two_stage_lcb", cfg, seed=0)
    res = ts.select(cands, trs)
    assert res.selected_index in (0, 1)
    assert ts.rollouts_executed == 2
    assert ts.rollouts_total_possible == 4

    # 2) BPR pulls untried arms first, then prefers higher-reward arm
    bpr = build_selector("bpr", SelectionConfig(bandit_window=20, bpr_sigma=0.5), seed=0)
    r0 = bpr.select(cands[:2], trs, force=True)
    assert np.isinf(r0.diagnostics[r0.selected_index].score)
    bpr.observe_reward(0, 1.0)
    r1 = bpr.select(cands[:2], trs, force=True)
    assert r1.selected_index == 1
    bpr.observe_reward(1, -1.0)
    for _ in range(5):
        bpr.observe_reward(0, 1.0)
    r2 = bpr.select(cands[:2], trs, force=True)
    assert r2.selected_index == 0

    # 3) JSRL follows guide for current_horizon steps, switches to explore, and shrinks horizon
    j_cfg = SelectionConfig(jsrl_init_horizon=2, jsrl_horizon_step=1, jsrl_eval_episodes=2, select_every_k=10)
    jsrl = build_selector("jsrl", j_cfg, seed=0, guide_index=0, explore_index=1)
    assert jsrl.select(cands[:2], trs).selected_index == 0
    jsrl.observe_reward(0, 0.5, done=False)
    assert jsrl.select(cands[:2], trs).selected_index == 0
    jsrl.observe_reward(0, 0.5, done=False)
    # Must bypass select_every_k=10 cache right at horizon boundary!
    assert jsrl.select(cands[:2], trs).selected_index == 1
    jsrl.observe_reward(1, 0.5, done=True)
    for _ in range(3):
        jsrl.observe_reward(0, 1.0, done=True)
    assert jsrl.current_horizon == 1
