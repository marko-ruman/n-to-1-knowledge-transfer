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

    agent = DoubleDQNAgent(num_actions=18, batch_size=4, device="cpu")
    loss = agent.update_step(buf, rng=rng)
    assert np.isfinite(loss)

    fqe = FittedQEvaluator(num_actions=18, device="cpu")
    stats = fqe.train_on_buffer(buf, policy_fn=lambda s: torch.zeros(s.shape[0], dtype=torch.long), num_steps=3, batch_size=4)
    assert np.isfinite(stats["mean_loss"])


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
