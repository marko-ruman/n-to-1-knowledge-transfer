"""Tabular environment models H_i (exact, noisy, and online-learned) + Tabular Q_0 learner."""

from __future__ import annotations

import math
import numpy as np

from n_to_1.envs.tabular_mdp import StochasticGridworldMDP


class TabularWorldModel:
    """Environment model H_i for tabular MDPs.

    Supports:
      - Pre-trained source models (exact or perturbed with controllable noise_level).
      - Online empirical models learned incrementally from target transitions.
    """

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        P: np.ndarray | None = None,
        R: np.ndarray | None = None,
        done_mask: np.ndarray | None = None,
        mode: str = "sample",
        noise_level: float = 0.0,
        reward_noise_std: float = 0.0,
        prior_alpha: float = 0.1,
        seed: int = 0,
        name: str = "tabular_model",
    ) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.mode = mode
        self.name = name
        self.rng = np.random.default_rng(seed)

        if P is None:
            # Online empirical model initialized with uniform Laplace prior
            alpha = float(prior_alpha)
            self.online = True
            self.counts = np.full((num_states, num_actions, num_states), alpha, dtype=np.float64)
            self.count_totals = np.sum(self.counts, axis=2)
            self.r_sum = np.zeros((num_states, num_actions, num_states), dtype=np.float64)
            self.d_sum = np.zeros(num_states, dtype=np.float64)
            self.d_cnt = np.full(num_states, alpha, dtype=np.float64)
            self.P = self.counts / self.count_totals[:, :, None]
            self.R = np.zeros((num_states, num_actions, num_states), dtype=np.float64)
            self.r_sa = np.zeros((num_states, num_actions), dtype=np.float64)
            self.done_probs = np.zeros(num_states, dtype=np.float64)
            self.cdf = np.cumsum(self.P, axis=2)
            self.p_sq_sum = np.sum(self.P * self.P, axis=2)
        else:
            self.online = False
            P_base = P.astype(np.float64).copy()
            if noise_level > 0.0:
                uniform = np.full_like(P_base, 1.0 / num_states)
                P_base = (1.0 - noise_level) * P_base + noise_level * uniform
                P_base /= P_base.sum(axis=2, keepdims=True)
            self.P = P_base
            R_base = R.astype(np.float64).copy()
            if reward_noise_std > 0.0:
                R_base = R_base + self.rng.normal(0.0, reward_noise_std, size=R_base.shape)
            self.R = R_base
            self.done_probs = (
                done_mask.astype(np.float64).copy()
                if done_mask is not None
                else np.zeros(num_states, dtype=np.float64)
            )
            self.r_sa = np.sum(self.P * self.R, axis=2)
            self.cdf = np.cumsum(self.P, axis=2)
            self.p_sq_sum = np.sum(self.P * self.P, axis=2)
            self.sparse_ns: np.ndarray | None = None
            self.sparse_cdf: np.ndarray | None = None
            self._build_sparse_if_compact()
        if self.online:
            self.sparse_ns = None
            self.sparse_cdf = None

    def _build_sparse_if_compact(self, max_k: int = 4) -> None:
        nz_counts = np.sum(self.P > 0.0, axis=2)
        k = int(np.max(nz_counts))
        if k <= max_k:
            S, A = self.num_states, self.num_actions
            sparse_ns = np.zeros((S, A, k), dtype=np.int64)
            sparse_cdf = np.ones((S, A, k), dtype=np.float64)
            for s in range(S):
                for a in range(A):
                    nz = np.flatnonzero(self.P[s, a] > 0.0)
                    sparse_ns[s, a, : len(nz)] = nz
                    if len(nz) < k:
                        sparse_ns[s, a, len(nz) :] = nz[-1]
                    sparse_cdf[s, a, : len(nz)] = np.cumsum(self.P[s, a, nz])
                    sparse_cdf[s, a, -1] = 1.0
            self.sparse_ns = sparse_ns
            self.sparse_cdf = sparse_cdf

    @classmethod
    def from_mdp(
        cls,
        mdp: StochasticGridworldMDP,
        mode: str = "sample",
        noise_level: float = 0.0,
        reward_noise_std: float = 0.0,
        seed: int = 0,
        name: str = "H",
    ) -> "TabularWorldModel":
        return cls(
            num_states=mdp.num_states,
            num_actions=mdp.num_actions,
            P=mdp.P,
            R=mdp.R,
            done_mask=mdp.done_mask,
            mode=mode,
            noise_level=noise_level,
            reward_noise_std=reward_noise_std,
            seed=seed,
            name=name,
        )

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        """Incrementally update online empirical dynamics & reward model in O(S)."""
        if not self.online:
            return
        self.counts[state, action, next_state] += 1.0
        self.count_totals[state, action] += 1.0
        self.r_sum[state, action, next_state] += float(reward)

        tot = self.count_totals[state, action]
        p_row = self.counts[state, action] / tot
        self.P[state, action] = p_row
        self.R[state, action, next_state] = (
            self.r_sum[state, action, next_state] / self.counts[state, action, next_state]
        )
        self.r_sa[state, action] = float(np.dot(p_row, self.R[state, action]))
        self.cdf[state, action] = np.cumsum(p_row)
        self.p_sq_sum[state, action] = float(np.dot(p_row, p_row))

        self.d_cnt[next_state] += 1.0
        if done:
            self.d_sum[next_state] += 1.0
        self.done_probs[next_state] = self.d_sum[next_state] / self.d_cnt[next_state]

    def rollout_step(self, state: int, action: int) -> tuple[int, float, float]:
        """Advance one simulated step returning (next_state, reward, done_prob)."""
        if self.mode == "argmax":
            ns = int(np.argmax(self.P[state, action]))
        else:
            u = float(self.rng.random())
            ns = int(np.searchsorted(self.cdf[state, action], u, side="right"))
            if ns >= self.num_states:
                ns = self.num_states - 1
        r = float(self.R[state, action, ns])
        d_prob = float(self.done_probs[ns])
        return ns, r, d_prob

    def one_step_error(
        self, state: int, action: int, reward: float, next_state: int, done: bool
    ) -> tuple[float, float, float]:
        """Return decomposed 1-step errors (eps_s, eps_r, eps_d) in O(1)."""
        sq = max(0.0, float(self.p_sq_sum[state, action]) - 2.0 * float(self.P[state, action, next_state]) + 1.0)
        eps_s = math.sqrt(sq)
        eps_r = abs(float(reward) - float(self.r_sa[state, action]))
        eps_d = abs((1.0 if done else 0.0) - float(self.done_probs[next_state]))
        return eps_s, eps_r, eps_d

    def rollout_step_batch(self, states: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized rollout step for batch of [M] states and actions."""
        if self.mode == "argmax":
            ns = np.argmax(self.P[states, actions], axis=1)
        elif self.sparse_cdf is not None and self.sparse_ns is not None:
            u = self.rng.random((states.shape[0], 1))
            cdfs = self.sparse_cdf[states, actions]
            k_idx = np.sum(cdfs < u, axis=1)
            k_idx = np.minimum(k_idx, self.sparse_cdf.shape[2] - 1)
            ns = self.sparse_ns[states, actions, k_idx]
        else:
            u = self.rng.random((states.shape[0], 1))
            cdfs = self.cdf[states, actions]
            ns = np.sum(cdfs < u, axis=1)
            ns = np.minimum(ns, self.num_states - 1)
        r = self.R[states, actions, ns]
        d_prob = self.done_probs[ns]
        return ns, r, d_prob

    def one_step_error_batch(
        self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray, next_states: np.ndarray, dones: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized 1-step decomposed errors for batch of [M] transitions."""
        sq = np.maximum(0.0, self.p_sq_sum[states, actions] - 2.0 * self.P[states, actions, next_states] + 1.0)
        eps_s = np.sqrt(sq)
        eps_r = np.abs(rewards - self.r_sa[states, actions])
        eps_d = np.abs(dones - self.done_probs[next_states])
        return eps_s, eps_r, eps_d


class TabularQLearner:
    """Off-policy tabular Q-learner for Q_0 in Tier-1 Experiment 3."""

    def __init__(
        self,
        num_states: int,
        num_actions: int,
        gamma: float = 0.95,
        alpha: float = 0.2,
        seed: int = 0,
    ) -> None:
        self.num_states = num_states
        self.num_actions = num_actions
        self.gamma = gamma
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.Q = self.rng.normal(0.0, 0.05, size=(num_states, num_actions))
        self.replay: list[tuple[int, int, float, int, bool]] = []

    def update(self, state: int, action: int, reward: float, next_state: int, done: bool, replay_updates: int = 8) -> None:
        tr = (int(state), int(action), float(reward), int(next_state), bool(done))
        self.replay.append(tr)
        self._td_update(*tr)
        n_rep = len(self.replay)
        if n_rep > 1 and replay_updates > 0:
            idxs = self.rng.integers(0, n_rep, size=min(replay_updates, n_rep))
            for idx in idxs:
                self._td_update(*self.replay[int(idx)])

    def _td_update(self, s: int, a: int, r: float, ns: int, done: bool) -> None:
        target = r + (0.0 if done else self.gamma * float(np.max(self.Q[ns])))
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
