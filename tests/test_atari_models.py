"""Unit tests for Tier-2 Atari networks, replay buffer, world model, FQE, and neural rollouts."""

import numpy as np
import pytest
import torch

from n_to_1.agents.dqn import AtariReplayBuffer, DoubleDQNAgent, NatureQNetwork
from n_to_1.agents.fqe import FittedQEvaluator
from n_to_1.envs.atari_wrappers import SwitchingAtariEnv, make_atari_env
from n_to_1.selection.criteria import build_selector
from n_to_1.types import CandidateSkill, SelectionConfig, Transition
from n_to_1.world_models.trainer import WorldModelTrainer
from n_to_1.world_models.unet_world_model import AtariWorldModel


def test_nature_dqn_and_replay_buffer_sequences(tmp_path) -> None:
    net = NatureQNetwork(in_channels=4, num_actions=18, dueling=False)
    x = torch.randint(0, 256, (2, 4, 84, 84), dtype=torch.uint8)
    out = net(x)
    assert out.shape == (2, 18)

    buf = AtariReplayBuffer(capacity=100)
    rng = np.random.default_rng(0)
    obs = rng.integers(0, 255, size=(4, 84, 84), dtype=np.uint8)
    for step in range(40):
        next_obs = np.concatenate([obs[1:], rng.integers(0, 255, size=(1, 84, 84), dtype=np.uint8)], axis=0)
        done = (step == 19) or (step == 39)
        buf.push(obs, step % 18, float((step % 3) - 1), next_obs, done=done, raw_reward=float(step), ep_start=(step in (0, 20)))
        obs = rng.integers(0, 255, size=(4, 84, 84), dtype=np.uint8) if done else next_obs

    s, a, r, sn, d = buf.sample(8, rng=rng)
    assert s.shape == (8, 4, 84, 84)
    assert sn.shape == (8, 4, 84, 84)

    s0, act, rew, tgt, dones = buf.sample_sequences(batch_size=4, seq_len=6, rng=rng)
    assert s0.shape == (4, 4, 84, 84)
    assert act.shape == (4, 6)
    assert tgt.shape == (4, 6, 84, 84)
    # No intermediate episode breaks allowed inside sequence
    assert not np.any(dones[:, :-1])

    # Save & reload
    p = tmp_path / "buf.npz"
    buf.save(p)
    buf2 = AtariReplayBuffer.load(p)
    assert len(buf2) == len(buf)


@pytest.mark.parametrize("reward_mode", ["categorical_3", "symlog_twohot"])
def test_unet_world_model_and_trainer_and_neural_selector(reward_mode: str, tmp_path) -> None:
    wm = AtariWorldModel(num_actions=18, base_channels=16, cond_dim=64, reward_mode=reward_mode)
    s = torch.rand(3, 4, 84, 84)
    a = torch.tensor([0, 3, 17], dtype=torch.long)
    nf, rl, dl = wm(s, a)
    assert nf.shape == (3, 1, 84, 84)
    assert dl.shape == (3,)
    assert nf.min() >= 0.0 and nf.max() <= 1.0

    # Check rollout step + neural selector across arbitrary horizon L=7
    q1 = NatureQNetwork(4, 18)
    q2 = NatureQNetwork(4, 18)
    tr_list = [
        Transition(
            state=np.random.randint(0, 255, (4, 84, 84), dtype=np.uint8),
            action=1,
            reward=0.0,
            next_state=np.random.randint(0, 255, (4, 84, 84), dtype=np.uint8),
            done=False,
        )
        for _ in range(3)
    ]
    cands = [CandidateSkill("Q1", q1, wm), CandidateSkill("Q2", q2, wm)]
    cfg = SelectionConfig(horizon_L=7, batch_M=3, gamma=0.99, use_bf16=False)
    res = build_selector("value_aware_lcb", cfg).select(cands, tr_list, device="cpu")
    assert res.selected_index in (0, 1)

    # Trainer smoke test (1-step + multi-step)
    trainer = WorldModelTrainer(wm, lr=1e-3, use_bf16=False, device="cpu")
    buf = AtariReplayBuffer(capacity=50)
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    for t in range(25):
        nxt = obs.copy()
        nxt[-1, 10:14, 10 + t : 14 + t] = 200
        buf.push(obs, 1, 0.0 if t % 5 else 1.0, nxt, done=(t == 24), ep_start=(t == 0))
        obs = nxt

    m1 = trainer.train_step_from_buffer(buf, batch_size=4, rollout_k=3, p_scheduled_sampling=0.5)
    assert np.isfinite(m1["loss"])

    s0, act, rew, tgt, _ = buf.sample_sequences(2, seq_len=5)
    gif_path = tmp_path / "diag.gif"
    trainer.save_rollout_gif(s0, act, tgt, gif_path)
    assert gif_path.exists()


def test_fqe_and_double_dqn_smoke() -> None:
    buf = AtariReplayBuffer(capacity=40)
    rng = np.random.default_rng(1)
    obs = rng.integers(0, 255, (4, 84, 84), dtype=np.uint8)
    for i in range(20):
        nxt = rng.integers(0, 255, (4, 84, 84), dtype=np.uint8)
        buf.push(obs, i % 18, 0.0, nxt, done=(i == 19), ep_start=(i == 0))
        obs = nxt

    agent = DoubleDQNAgent(num_actions=18, batch_size=4, n_step=3, loss_type="mse", device="cpu")
    loss = agent.update_step(buf, rng=rng)
    assert np.isfinite(loss)
    assert np.isfinite(agent.last_mean_q)

    fqe = FittedQEvaluator(num_actions=18, device="cpu")
    stats = fqe.train_on_buffer(buf, policy_fn=lambda s: torch.zeros(s.shape[0], dtype=torch.long), num_steps=3, batch_size=4)
    assert np.isfinite(stats["mean_loss"])

    # Verify FQE does not inflate Q on negative-reward constant-action transitions
    neg_buf = AtariReplayBuffer(capacity=40)
    ext_buf = AtariReplayBuffer(capacity=40)
    obs_neg = rng.integers(0, 255, (4, 84, 84), dtype=np.uint8)
    for i in range(25):
        nxt = rng.integers(0, 255, (4, 84, 84), dtype=np.uint8)
        neg_buf.push(obs_neg, 0, -1.0, nxt, done=(i == 24), ep_start=(i == 0))
        ext_buf.push(obs_neg, i % 18, 0.0, nxt, done=(i == 24), ep_start=(i == 0))
        obs_neg = nxt
    fqe_neg = FittedQEvaluator(num_actions=18, lr=5e-4, target_sync_freq=10, device="cpu")
    neg_stats = fqe_neg.train_on_buffer(
        neg_buf,
        policy_fn=lambda s: torch.zeros(s.shape[0], dtype=torch.long),
        num_steps=50,
        batch_size=8,
        seed=0,
        extra_margin_buffer=ext_buf,
    )
    assert neg_stats["mean_q_pi"] < 0.0


def test_n_step_sampling_and_trimmed_save(tmp_path) -> None:
    # Capacity 8, push 10 transitions to exercise ring wrap-around + terminal truncation
    buf = AtariReplayBuffer(capacity=8)
    for t in range(10):
        obs = np.full((4, 84, 84), t, dtype=np.uint8)
        nxt = np.full((4, 84, 84), t + 1, dtype=np.uint8)
        done = (t == 5)
        buf.push(obs, t % 18, float(t + 1), nxt, done=done, ep_start=(t in (0, 6)))

    rng = np.random.default_rng(0)
    s, a, r_n, sn, d_n, g_n = buf.sample_n_step(batch_size=16, n_step=3, gamma=0.5, rng=rng)
    assert s.shape == (16, 4, 84, 84)
    assert sn.shape == (16, 4, 84, 84)
    # Check each returned gamma_n is in {0.5, 0.25, 0.125}
    assert set(np.round(g_n, 4)).issubset({0.5, 0.25, 0.125})

    # Verify save(max_transitions=5) keeps chronological last 5 transitions
    p = tmp_path / "trimmed.npz"
    buf.save(p, max_transitions=5)
    buf2 = AtariReplayBuffer.load(p)
    assert len(buf2) == 5
    assert buf2.ep_starts[0]
    assert np.array_equal(buf2.actions[:5], np.array([5, 6, 7, 8, 9]) % 18)


def test_atari_unified_action_space_and_switching_env() -> None:
    env = make_atari_env("PongNoFrameskip-v4", seed=0, full_action_space=True)
    assert env.action_space.n == 18
    obs, _ = env.reset()
    assert obs.shape == (4, 84, 84)
    assert obs.dtype == np.uint8
    env.close()

    sw = SwitchingAtariEnv(["PongNoFrameskip-v4", "SpaceInvadersNoFrameskip-v4"], switch_every_episodes=1, seed=0)
    obs1, info1 = sw.reset()
    assert info1["active_task_idx"] == 0
    obs2, info2 = sw.reset()
    assert info2["active_task_idx"] == 1
    sw.close()


def test_action_permuted_wrappers_and_neural_eval() -> None:
    import importlib.util
    from pathlib import Path
    from n_to_1.selection.rollout_engine import evaluate_candidates_neural

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_run_atari_experiment.py"
    spec = importlib.util.spec_from_file_location("run_atari_exp", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    perm = mod.PONG_FLIP_PERM
    assert len(perm) == 18
    assert sorted(perm) == list(range(18))
    assert all(perm[perm[a]] == a for a in range(18))

    q_base = NatureQNetwork(4, 18).eval()
    wm_base = AtariWorldModel(num_actions=18, base_channels=16, cond_dim=64).eval()
    q_perm = mod.ActionPermutedQ(q_base, perm).eval()
    wm_perm = mod.ActionPermutedWM(wm_base, perm, name="H_flipped").eval()

    x = torch.rand(2, 4, 84, 84)
    q_orig = q_base(x)
    q_mapped = q_perm(x)
    assert torch.allclose(q_mapped[:, 2], q_orig[:, 5])
    assert torch.allclose(q_mapped[:, 5], q_orig[:, 2])

    a = torch.tensor([2, 5], dtype=torch.long)
    a_mapped = torch.tensor([perm[2], perm[5]], dtype=torch.long)
    nf_p, rl_p, dl_p = wm_perm(x, a)
    nf_b, rl_b, dl_b = wm_base(x, a_mapped)
    assert torch.allclose(nf_p, nf_b)
    assert torch.allclose(rl_p, rl_b)
    assert torch.allclose(dl_p, dl_b)

    tr_list = [
        Transition(
            state=np.random.randint(0, 255, (4, 84, 84), dtype=np.uint8),
            action=2,
            reward=0.0,
            next_state=np.random.randint(0, 255, (4, 84, 84), dtype=np.uint8),
            done=False,
        )
        for _ in range(3)
    ]
    cands = [CandidateSkill("Q_Normal", q_base, wm_base), CandidateSkill("Q_Flipped", q_perm, wm_perm)]
    cfg = SelectionConfig(horizon_L=4, batch_M=3, gamma=0.99, use_bf16=False)
    diags, best_idx = evaluate_candidates_neural(cands, tr_list, cfg, device="cpu")
    assert len(diags) == 2
    assert best_idx in (0, 1)
    assert all(np.isfinite(d.delta_corrected) and np.isfinite(d.eps_m) for d in diags)


def test_world_model_v2_features_calibration_and_v1_compat(tmp_path) -> None:
    import importlib.util
    from pathlib import Path

    torch.manual_seed(0)
    x = torch.rand(2, 4, 84, 84)
    a = torch.tensor([1, 4], dtype=torch.long)

    # 1) Simulate legacy v1 checkpoint without v2 config keys and verify strict load
    wm_v1 = AtariWorldModel(num_actions=18, base_channels=16, cond_dim=64, name="H_v1").eval()
    v1_path = tmp_path / "wm_v1.pt"
    wm_v1.save(v1_path)
    ckpt = torch.load(v1_path, map_location="cpu", weights_only=False)
    for k in ("use_coord_conv", "use_bottleneck_attn", "multiscale_reward_head", "reward_logit_offset"):
        ckpt["config"].pop(k, None)
    torch.save(ckpt, v1_path)
    wm_v1_loaded = AtariWorldModel.load(v1_path, device="cpu")
    nf1, rl1, dl1 = wm_v1(x, a)
    nf1_l, rl1_l, dl1_l = wm_v1_loaded(x, a)
    assert torch.allclose(nf1, nf1_l)
    assert torch.allclose(rl1, rl1_l)
    assert torch.allclose(dl1, dl1_l)
    assert wm_v1_loaded.mid_attn is None
    assert wm_v1_loaded.reward_logit_offset is None

    # 2) Exact Bayes logit calibration math under weighted cross-entropy
    weights = (2.5, 0.5, 2.5)
    offsets = tuple(float(np.log(w)) for w in weights)
    true_p = torch.tensor([[0.0, 0.95, 0.05]], dtype=torch.float32)
    w_t = torch.tensor([weights], dtype=torch.float32)
    bayes_opt_logits = torch.log((true_p * w_t).clamp(min=1e-12))

    wm_uncal = AtariWorldModel(num_actions=18, base_channels=16, cond_dim=64).eval()
    wm_cal = AtariWorldModel(
        num_actions=18,
        base_channels=16,
        cond_dim=64,
        use_coord_conv=True,
        use_bottleneck_attn=True,
        multiscale_reward_head=True,
        reward_logit_offset=offsets,
        name="H_v2",
    ).eval()
    uncal_exp = float(wm_uncal.expected_reward_from_logits(bayes_opt_logits).item())
    cal_exp = float(wm_cal.expected_reward_from_logits(bayes_opt_logits).item())
    assert uncal_exp > 0.15  # Uncalibrated weighted CE inflates expected reward
    assert abs(cal_exp - 0.05) < 1e-5

    # 3) Save/reload v2 checkpoint + ActionPermutedWM compatibility
    v2_path = tmp_path / "wm_v2.pt"
    wm_cal.save(v2_path)
    wm_v2_loaded = AtariWorldModel.load(v2_path, device="cpu")
    assert wm_v2_loaded.use_coord_conv and wm_v2_loaded.use_bottleneck_attn and wm_v2_loaded.multiscale_reward_head
    nf2, rl2, dl2 = wm_cal(x, a)
    nf2_l, rl2_l, dl2_l = wm_v2_loaded(x, a)
    assert nf2.shape == (2, 1, 84, 84) and nf2.min() >= 0.0 and nf2.max() <= 1.0
    assert torch.allclose(nf2, nf2_l)
    assert torch.allclose(rl2, rl2_l)
    assert torch.allclose(dl2, dl2_l)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "05_run_atari_experiment.py"
    spec = importlib.util.spec_from_file_location("run_atari_exp_v2", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    wm_perm = mod.ActionPermutedWM(wm_v2_loaded, mod.PONG_FLIP_PERM, name="H_v2_flip").eval()
    nf_p, rl_p, dl_p = wm_perm(x, torch.tensor([2, 5], dtype=torch.long))
    nf_b, rl_b, dl_b = wm_v2_loaded(x, torch.tensor([mod.PONG_FLIP_PERM[2], mod.PONG_FLIP_PERM[5]], dtype=torch.long))
    assert torch.allclose(nf_p, nf_b) and torch.allclose(rl_p, rl_b) and torch.allclose(dl_p, dl_b)

    # 4) Live chunked BPTT + foreground/sprite weighting training step + GIF export
    trainer = WorldModelTrainer(
        wm_cal,
        lr=1e-3,
        motion_weight=20.0,
        foreground_weight=8.0,
        static_clip=0.0,
        smooth_l1_beta=0.005,
        bptt_chunk=3,
        reward_class_weights=weights,
        use_bf16=False,
        device="cpu",
    )
    assert trainer.amp_label == "fp32" and trainer.scaler is None
    buf = AtariReplayBuffer(capacity=50)
    obs = np.zeros((4, 84, 84), dtype=np.uint8)
    for t in range(25):
        nxt = obs.copy()
        nxt[-1, 20:22, 20 + t : 22 + t] = 255
        buf.push(obs, 1, 1.0 if (t % 6 == 0) else 0.0, nxt, done=(t == 24), ep_start=(t == 0))
        obs = nxt

    metrics = trainer.train_step_from_buffer(buf, batch_size=2, rollout_k=6, p_scheduled_sampling=0.5)
    assert np.isfinite(metrics["loss"])
    assert wm_cal.mid_attn is not None
    assert wm_cal.mid_attn.proj.weight.grad is not None and torch.any(wm_cal.mid_attn.proj.weight.grad != 0)
    assert wm_cal.reward_head[0].weight.grad is not None and torch.any(wm_cal.reward_head[0].weight.grad != 0)

    s0, act, rew, tgt, _ = buf.sample_sequences(1, seq_len=5)
    gif_path = tmp_path / "diag_v2.gif"
    trainer.save_rollout_gif(s0, act, tgt, gif_path)
    assert gif_path.exists()


def test_gate4_runner_features_and_analyzer_grouping() -> None:
    import importlib.util
    import json
    from pathlib import Path
    import tempfile

    # 1) Load runner module and test max_steps, eps annealing, fixed selector, SW-UCB window, and online_h0 replay step
    runner_path = Path(__file__).resolve().parents[1] / "scripts" / "05_run_atari_experiment.py"
    spec = importlib.util.spec_from_file_location("run_atari_exp_g4", runner_path)
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    class _DummyEnv:
        def __init__(self) -> None:
            self.t = 0

        def reset(self):
            self.t = 0
            return np.zeros((4, 84, 84), dtype=np.uint8), {"active_task_idx": 1}

        def step(self, action: int):
            self.t += 1
            obs = np.full((4, 84, 84), self.t % 200, dtype=np.uint8)
            done = self.t >= 5
            return obs, 1.0, done, False, {"raw_reward": 2.0}

    q0 = NatureQNetwork(4, 18).eval()
    q1 = NatureQNetwork(4, 18).eval()
    wm = AtariWorldModel(num_actions=18, base_channels=16, cond_dim=64).eval()
    cands = [CandidateSkill("Q_Partial", q0, wm), CandidateSkill("Q_Scratch", q1, wm)]
    cfg = SelectionConfig(horizon_L=2, batch_M=2, bandit_window=500, bandit_c=0.5)

    # fixed_index=1 should select candidate 1 on every step after warmup (and stop at max_steps=10 -> 2 eps)
    fixed_sel = build_selector("fixed", cfg, seed=0, fixed_index=1, label="fixed_1")
    h0_trainer = WorldModelTrainer(wm, lr=1e-3, use_bf16=False, device="cpu")
    q0_buf = AtariReplayBuffer(capacity=50)
    res = runner.run_atari_eval_episodes(
        _DummyEnv(),
        cands,
        fixed_sel,
        n_episodes=20,
        oracle_fn=lambda ep, info: 1,
        rng=np.random.default_rng(0),
        epsilon=0.15,
        eps_end=0.02,
        eps_decay_steps=10,
        max_steps=10,
        q0_buffer=q0_buf,
        h0_trainer=h0_trainer,
        q0_index=1,
        q0_train_freq=2,
        h0_update_every=2,
        h0_multistep=True,
    )
    assert len(res["raw_returns"]) == 2
    assert res["raw_returns"] == [10.0, 10.0]
    assert "q0_eval_history" in res
    assert h0_trainer.steps >= 1
    assert not wm.training  # restored to eval mode after online update

    # Verify sliding_bandit receives custom bandit_window=500
    sb = build_selector("sliding_bandit", cfg, seed=0)
    assert sb._window.maxlen == 500

    # 2) Verify 06_analyze_runs.py separates exp4_frac*, exp3 envs/onlineH0, SW-UCB windows, and fixed arms
    ana_path = Path(__file__).resolve().parents[1] / "scripts" / "06_analyze_runs.py"
    spec2 = importlib.util.spec_from_file_location("analyze_runs_g4", ana_path)
    assert spec2 is not None and spec2.loader is not None
    ana = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ana)

    fake_res = {"raw_returns": [1.0], "clip_returns": [1.0], "oracle_accs": [0.5]}
    samples = [
        ("exp1b_value_aware_lcb_s0.json", {"experiment": "exp1b", "selector": "value_aware_lcb", "horizon_L": 60, "decoupled": False}),
        ("exp4_frac0.05_value_aware_lcb_s0.json", {"experiment": "exp1b", "selector": "value_aware_lcb", "horizon_L": 60, "decoupled": False}),
        ("exp2a_sliding_bandit_s0.json", {"experiment": "exp2a", "selector": "sliding_bandit", "bandit_window": 50, "horizon_L": 60, "decoupled": False}),
        ("exp2a_sliding_bandit_W500_s0.json", {"experiment": "exp2a", "selector": "sliding_bandit", "bandit_window": 500, "horizon_L": 60, "decoupled": False}),
        ("exp3_pong_fixed0_s0.json", {"experiment": "exp3", "selector": "fixed", "fixed_index": 0, "target_env": "PongNoFrameskip-v4", "online_h0": False, "horizon_L": 60, "decoupled": False}),
        ("exp3_pong_fixed1_s0.json", {"experiment": "exp3", "selector": "fixed", "fixed_index": 1, "target_env": "PongNoFrameskip-v4", "online_h0": False, "horizon_L": 60, "decoupled": False}),
        ("exp3_pong_onlineH0_value_aware_lcb_s0.json", {"experiment": "exp3", "selector": "value_aware_lcb", "target_env": "PongNoFrameskip-v4", "online_h0": True, "horizon_L": 60, "decoupled": False}),
        ("exp3_breakout_value_aware_lcb_s0.json", {"experiment": "exp3", "selector": "value_aware_lcb", "target_env": "BreakoutNoFrameskip-v4", "online_h0": False, "horizon_L": 60, "decoupled": False}),
    ]
    with tempfile.TemporaryDirectory() as td:
        runs_dir = Path(td) / "runs"
        out_dir = Path(td) / "out"
        runs_dir.mkdir()
        out_dir.mkdir()
        for fname, args in samples:
            (runs_dir / fname).write_text(json.dumps({"args": args, "results": fake_res}), encoding="utf-8")
        # Add an in-progress run whose _episodes.jsonl mixes q0_eval and episode rows
        inprog_meta = {"experiment": "exp3", "selector": "value_aware_lcb", "target_env": "PongNoFrameskip-v4", "online_h0": True, "horizon_L": 60, "decoupled": False}
        (runs_dir / "exp3_pong_onlineH0_value_aware_lcb_s1_meta.json").write_text(json.dumps({"args": inprog_meta}), encoding="utf-8")
        (runs_dir / "exp3_pong_onlineH0_value_aware_lcb_s1_episodes.jsonl").write_text(
            json.dumps({"type": "q0_eval", "step": 25000, "q0_eval_raw": -10.0, "q0_eval_clip": -10.0}) + "\n"
            + json.dumps({"episode": 1, "raw_return": 2.0, "clip_return": 2.0, "oracle_acc": 0.6}) + "\n",
            encoding="utf-8",
        )
        rows, _ = ana._analyze_experiments(runs_dir, out_dir)
        keys = {(r["experiment"], r["selector"]) for r in rows}
        assert keys == {
            ("exp1b", "value_aware_lcb"),
            ("exp4_frac0.05", "value_aware_lcb"),
            ("exp2a", "sliding_bandit"),
            ("exp2a", "sliding_bandit_W500"),
            ("exp3_pong", "fixed_0"),
            ("exp3_pong", "fixed_1"),
            ("exp3_pong_onlineH0", "value_aware_lcb"),
            ("exp3_breakout", "value_aware_lcb"),
        }


def test_ale_mode_difficulty_and_exp5_grouping() -> None:
    import importlib.util
    import json
    import tempfile
    from pathlib import Path

    env = make_atari_env("PongNoFrameskip-v4", seed=0, full_action_space=True, mode=0, difficulty=2)
    obs, _ = env.reset()
    assert obs.shape == (4, 84, 84)
    env.close()

    ana_path = Path(__file__).resolve().parents[1] / "scripts" / "06_analyze_runs.py"
    spec = importlib.util.spec_from_file_location("analyze_runs_g5", ana_path)
    assert spec is not None and spec.loader is not None
    ana = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ana)

    fake_res = {"raw_returns": [1.0], "clip_returns": [1.0], "oracle_accs": [0.5]}
    with tempfile.TemporaryDirectory() as td:
        runs_dir = Path(td) / "runs"
        out_dir = Path(td) / "out"
        runs_dir.mkdir()
        out_dir.mkdir()
        (runs_dir / "exp5_zs.json").write_text(
            json.dumps({"args": {"experiment": "exp5", "selector": "two_stage_lcb", "target_env": "PongNoFrameskip-v4", "env_mode": 0, "env_difficulty": 2, "exp5_with_scratch": False, "horizon_L": 60}, "results": fake_res}),
            encoding="utf-8",
        )
        (runs_dir / "exp5_boot.json").write_text(
            json.dumps({"args": {"experiment": "exp5", "selector": "value_aware_lcb", "target_env": "PongNoFrameskip-v4", "env_mode": 0, "env_difficulty": 2, "exp5_with_scratch": True, "horizon_L": 60}, "results": fake_res}),
            encoding="utf-8",
        )
        rows, _ = ana._analyze_experiments(runs_dir, out_dir)
        assert {(r["experiment"], r["selector"]) for r in rows} == {
            ("exp5_pong_m0_d2", "two_stage_lcb"),
            ("exp5_pong_m0_d2_scratch", "value_aware_lcb"),
        }
