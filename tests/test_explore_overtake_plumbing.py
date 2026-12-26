"""Unit tests for episodic Q_Scratch exploration and separate action epsilon plumbing."""

import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from n_to_1.selection.criteria import build_selector
from n_to_1.types import CandidateSkill, SelectionConfig
from n_to_1.world_models.unet_world_model import AtariWorldModel


def _load_runner():
    runner_path = Path(__file__).resolve().parents[1] / "scripts" / "05_run_atari_experiment.py"
    spec = importlib.util.spec_from_file_location("run_atari_exp_explore", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_analyzer():
    ana_path = Path(__file__).resolve().parents[1] / "scripts" / "06_analyze_runs.py"
    spec = importlib.util.spec_from_file_location("analyze_runs_explore", ana_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ConstantActionQ(nn.Module):
    """Q-network that always strongly prefers `preferred_action`."""

    def __init__(self, preferred_action: int, num_actions: int = 18) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.preferred_action = preferred_action
        self.num_actions = num_actions

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros((x.shape[0], self.num_actions), device=x.device, dtype=torch.float32)
        out[:, self.preferred_action] = 10.0
        return out + 0.0 * self.dummy


class _RecordingEnv:
    def __init__(self, ep_len: int = 5) -> None:
        self.ep_len = ep_len
        self.t = 0
        self.actions: list[int] = []
        self.ep_actions: list[list[int]] = []

    def reset(self):
        self.t = 0
        self.ep_actions.append([])
        return np.zeros((4, 84, 84), dtype=np.uint8), {"active_task_idx": 1}

    def step(self, action: int):
        self.t += 1
        self.actions.append(int(action))
        self.ep_actions[-1].append(int(action))
        obs = np.full((4, 84, 84), self.t % 200, dtype=np.uint8)
        done = self.t >= self.ep_len
        return obs, 1.0, done, False, {"raw_reward": 2.0}


def test_explore_ep_full_override_ignores_fixed_selector() -> None:
    runner = _load_runner()
    wm = AtariWorldModel(num_actions=18, base_channels=16, cond_dim=64).eval()
    cands = [
        CandidateSkill("Q_Partial", _ConstantActionQ(3).eval(), wm),
        CandidateSkill("Q_Scratch", _ConstantActionQ(7).eval(), wm),
    ]
    cfg = SelectionConfig(horizon_L=2, batch_M=2)
    fixed_sel = build_selector("fixed", cfg, seed=0, fixed_index=0, label="fixed_0")
    env = _RecordingEnv(ep_len=5)

    res = runner.run_atari_eval_episodes(
        env,
        cands,
        fixed_sel,
        n_episodes=4,
        oracle_fn=lambda ep, info: 1,
        rng=np.random.default_rng(0),
        epsilon=0.0,
        q0_index=1,
        q0_explore_ep_start=1.0,
        q0_explore_ep_end=1.0,
        q0_explore_ep_decay_steps=10,
    )
    assert res["explore_ep_flags"] == [True, True, True, True]
    assert res["q0_fracs"] == [1.0, 1.0, 1.0, 1.0]
    assert res["exploit_raw_returns"] == []
    assert res["exploit_q0_fracs"] == []
    assert all(a == 7 for a in env.actions)


def test_explore_ep_decay_splits_explore_and_exploit_and_separates_action_eps() -> None:
    runner = _load_runner()
    wm = AtariWorldModel(num_actions=18, base_channels=16, cond_dim=64).eval()
    cands = [
        CandidateSkill("Q_Partial", _ConstantActionQ(3).eval(), wm),
        CandidateSkill("Q_Scratch", _ConstantActionQ(7).eval(), wm),
    ]
    cfg = SelectionConfig(horizon_L=2, batch_M=2)
    fixed_sel = build_selector("fixed", cfg, seed=0, fixed_index=0, label="fixed_0")
    env = _RecordingEnv(ep_len=5)

    # First episode starts at total_steps=0 -> p_exp=1.0 (explore, Q_Scratch with eps=1.0 random actions).
    # Subsequent episodes start at total_steps>=5 -> p_exp=0.0 (exploit, FixedSelector picks Q_Partial with eps=0.0).
    res = runner.run_atari_eval_episodes(
        env,
        cands,
        fixed_sel,
        n_episodes=4,
        oracle_fn=lambda ep, info: 1,
        rng=np.random.default_rng(42),
        epsilon=0.0,
        q0_index=1,
        q0_explore_ep_start=1.0,
        q0_explore_ep_end=0.0,
        q0_explore_ep_decay_steps=5,
        q0_action_eps_start=1.0,
        q0_action_eps_end=1.0,
        q0_action_eps_decay_steps=1,
    )
    assert res["explore_ep_flags"] == [True, False, False, False]
    assert res["q0_fracs"][0] == 1.0
    assert len(res["exploit_raw_returns"]) == 3
    assert len(res["exploit_q0_fracs"]) == 3
    # Episode 0 (explore, Q_Scratch, q0_action_eps=1.0) should take random actions (not all 7)
    assert any(a != 7 for a in env.ep_actions[0])
    # Later exploit episodes (after batch_M=2 warmup on episode 1) must be purely greedy action 3
    assert all(a == 3 for a in env.ep_actions[2])
    assert all(a == 3 for a in env.ep_actions[3])
    assert res["exploit_q0_fracs"][1] == 0.0
    assert res["exploit_q0_fracs"][2] == 0.0


def test_analyzer_groups_explore_runs_separately() -> None:
    import json
    import tempfile

    ana = _load_analyzer()
    fake_res = {"raw_returns": [1.0], "clip_returns": [1.0], "oracle_accs": [0.5]}
    samples = [
        (
            "exp3_pong_onlineH0_lcb_s0.json",
            {
                "experiment": "exp3",
                "selector": "value_aware_lcb",
                "target_env": "PongNoFrameskip-v4",
                "online_h0": True,
                "horizon_L": 60,
                "decoupled": False,
                "q0_explore_ep_start": 0.0,
                "q0_explore_ep_end": 0.0,
            },
        ),
        (
            "exp3_pong_explore_onlineH0_lcb_s0.json",
            {
                "experiment": "exp3",
                "selector": "value_aware_lcb",
                "target_env": "PongNoFrameskip-v4",
                "online_h0": True,
                "horizon_L": 60,
                "decoupled": False,
                "q0_explore_ep_start": 0.45,
                "q0_explore_ep_end": 0.0,
            },
        ),
        (
            "exp5_boot_onlineH0_lcb_s0.json",
            {
                "experiment": "exp5",
                "exp5_with_scratch": True,
                "selector": "value_aware_lcb",
                "target_env": "BreakoutNoFrameskip-v4",
                "env_mode": 0,
                "env_difficulty": 1,
                "horizon_L": 60,
                "decoupled": False,
            },
        ),
        (
            "exp5_boot_explore_onlineH0_lcb_s0.json",
            {
                "experiment": "exp5",
                "exp5_with_scratch": True,
                "selector": "value_aware_lcb",
                "target_env": "BreakoutNoFrameskip-v4",
                "env_mode": 0,
                "env_difficulty": 1,
                "horizon_L": 60,
                "decoupled": False,
                "q0_explore_ep_start": 0.45,
                "q0_explore_ep_end": 0.0,
            },
        ),
    ]
    with tempfile.TemporaryDirectory() as td:
        runs_dir = Path(td) / "runs"
        out_dir = Path(td) / "out"
        runs_dir.mkdir()
        out_dir.mkdir()
        for fname, args in samples:
            (runs_dir / fname).write_text(json.dumps({"args": args, "results": fake_res}), encoding="utf-8")
        rows, _ = ana._analyze_experiments(runs_dir, out_dir)
        exps = {r["experiment"] for r in rows}
        assert "exp3_pong_onlineH0" in exps
        assert "exp3_pong_onlineH0_explore" in exps
        assert "exp5_breakout_m0_d1_scratch" in exps
        assert "exp5_breakout_m0_d1_scratch_explore" in exps
