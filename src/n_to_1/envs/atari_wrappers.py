"""Standardized Atari ALE wrappers with unified 18-action space and non-stationary switches."""

from __future__ import annotations

from collections import deque
from typing import Any, Sequence

import cv2
import gymnasium as gym
import numpy as np


def register_ale() -> None:
    """Register ALE environments with gymnasium."""
    import ale_py

    gym.register_envs(ale_py)


class NoopResetEnv(gym.Wrapper):
    """Sample initial states by taking random number of no-ops on reset (action 0)."""

    def __init__(self, env: gym.Env, noop_max: int = 30) -> None:
        super().__init__(env)
        self.noop_max = noop_max
        self.noop_action = 0

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        noops = int(self.unwrapped.np_random.integers(1, self.noop_max + 1)) if hasattr(self.unwrapped, "np_random") else 1
        for _ in range(noops):
            obs, _, term, trunc, info = self.env.step(self.noop_action)
            if term or trunc:
                obs, info = self.env.reset(**kwargs)
        return obs, info


class MaxAndSkipEnv(gym.Wrapper):
    """Return only every `skip`-th frame while max-pooling last two frames."""

    def __init__(self, env: gym.Env, skip: int = 4) -> None:
        super().__init__(env)
        self._skip = skip
        self._obs_buffer = np.zeros((2, *env.observation_space.shape), dtype=np.uint8)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        total_reward = 0.0
        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        for i in range(self._skip):
            obs, reward, term, trunc, info = self.env.step(action)
            if i == self._skip - 2:
                self._obs_buffer[0] = obs
            if i == self._skip - 1:
                self._obs_buffer[1] = obs
            total_reward += float(reward)
            terminated = terminated or bool(term)
            truncated = truncated or bool(trunc)
            if terminated or truncated:
                break
        if self._skip == 1:
            max_frame = self._obs_buffer[1]
        else:
            max_frame = self._obs_buffer.max(axis=0)
        return max_frame, total_reward, terminated, truncated, info


class EpisodicLifeEnv(gym.Wrapper):
    """Make end-of-life == end-of-episode during training, only reset on true game over."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, term, trunc, info = self.env.step(action)
        self.was_real_done = bool(term or trunc)
        lives = info.get("lives", 0)
        if 0 < lives < self.lives:
            term = True
        self.lives = lives
        return obs, float(reward), term, trunc, info

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        if self.was_real_done:
            obs, info = self.env.reset(**kwargs)
        else:
            obs, _, _, _, info = self.env.step(0)
        self.lives = info.get("lives", 0)
        return obs, info


class FireResetEnv(gym.Wrapper):
    """Take action 1 (FIRE) on reset for games that require it to launch (e.g., Breakout)."""

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        obs, _, term, trunc, info = self.env.step(1)
        if term or trunc:
            obs, info = self.env.reset(**kwargs)
        return obs, info


class WarpFrame(gym.ObservationWrapper):
    """Warp frames to 84x84 grayscale uint8."""

    def __init__(self, env: gym.Env, width: int = 84, height: int = 84) -> None:
        super().__init__(env)
        self.width = width
        self.height = height
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(self.height, self.width), dtype=np.uint8
        )

    def observation(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        return cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)


class ClipRewardWithRawInfo(gym.Wrapper):
    """Clip rewards to {-1, 0, +1} while recording raw unclipped reward in info['raw_reward']."""

    def __init__(self, env: gym.Env, clip: bool = True) -> None:
        super().__init__(env)
        self.clip = clip

    def step(self, action: int) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, term, trunc, info = self.env.step(action)
        info = dict(info)
        info["raw_reward"] = float(reward)
        out_r = float(np.sign(reward)) if self.clip else float(reward)
        return obs, out_r, term, trunc, info


class FrameStack(gym.Wrapper):
    """Stack k consecutive 2D frames along axis 0 -> [k, H, W] uint8."""

    def __init__(self, env: gym.Env, k: int = 4) -> None:
        super().__init__(env)
        self.k = k
        self.frames: deque[np.ndarray] = deque(maxlen=k)
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(k, shp[0], shp[1]), dtype=np.uint8
        )

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._get_obs(), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, term, trunc, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_obs(), reward, term, trunc, info

    def _get_obs(self) -> np.ndarray:
        return np.stack(self.frames, axis=0)


class ActionRemapWrapper(gym.ActionWrapper):
    """Remap actions via a permutation table for same-visual dynamics shifts."""

    def __init__(self, env: gym.Env, action_map: Sequence[int] | None = None) -> None:
        super().__init__(env)
        n = env.action_space.n
        self.action_map = list(action_map) if action_map is not None else list(range(n))

    def set_action_map(self, action_map: Sequence[int]) -> None:
        self.action_map = list(action_map)

    def action(self, act: int) -> int:
        return int(self.action_map[int(act)])


def make_atari_env(
    env_id: str,
    seed: int = 0,
    clip_rewards: bool = True,
    episodic_life: bool = False,
    noop_max: int = 30,
    frame_skip: int = 4,
    repeat_action_probability: float = 0.0,
    full_action_space: bool = True,
    fire_reset: bool | None = None,
    mode: int | None = None,
    difficulty: int | None = None,
) -> gym.Env:
    """Create standardized Atari env on the unified 18-action ALE space."""
    register_ale()
    # Force NoFrameskip behavior regardless of v4/v5 naming
    kwargs: dict[str, Any] = {
        "full_action_space": full_action_space,
        "repeat_action_probability": repeat_action_probability,
    }
    if mode is not None:
        kwargs["mode"] = int(mode)
    if difficulty is not None:
        kwargs["difficulty"] = int(difficulty)
    if "NoFrameskip" not in env_id:
        kwargs["frameskip"] = 1
    env = gym.make(env_id, **kwargs)
    env.reset(seed=seed)
    if noop_max > 0:
        env = NoopResetEnv(env, noop_max=noop_max)
    env = MaxAndSkipEnv(env, skip=frame_skip)
    if episodic_life:
        env = EpisodicLifeEnv(env)
    use_fire = ("Breakout" in env_id) if fire_reset is None else fire_reset
    if use_fire:
        env = FireResetEnv(env)
    env = WarpFrame(env, width=84, height=84)
    env = ClipRewardWithRawInfo(env, clip=clip_rewards)
    env = FrameStack(env, k=4)
    return env


class SwitchingAtariEnv:
    """Non-stationary Atari benchmark supporting cross-game and same-visual dynamics switches."""

    def __init__(
        self,
        env_ids: Sequence[str],
        switch_every_episodes: int = 30,
        seed: int = 0,
        clip_rewards: bool = True,
        action_maps: Sequence[Sequence[int]] | None = None,
    ) -> None:
        self.env_ids = list(env_ids)
        self.switch_every_episodes = switch_every_episodes
        self.envs = [
            ActionRemapWrapper(
                make_atari_env(eid, seed=seed + i, clip_rewards=clip_rewards),
                action_map=action_maps[i] if action_maps is not None else None,
            )
            for i, eid in enumerate(self.env_ids)
        ]
        self.episode_count = 0
        self.active_idx = 0

    @property
    def active_env(self) -> gym.Env:
        return self.envs[self.active_idx]

    @property
    def active_name(self) -> str:
        return self.env_ids[self.active_idx]

    def reset(self) -> tuple[np.ndarray, dict[str, Any]]:
        self.active_idx = (self.episode_count // self.switch_every_episodes) % len(self.envs)
        self.episode_count += 1
        obs, info = self.active_env.reset()
        info = dict(info)
        info["active_task_idx"] = self.active_idx
        info["active_task_name"] = self.active_name
        return obs, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, rew, term, trunc, info = self.active_env.step(action)
        info = dict(info)
        info["active_task_idx"] = self.active_idx
        info["active_task_name"] = self.active_name
        return obs, rew, term, trunc, info

    def close(self) -> None:
        for e in self.envs:
            e.close()
