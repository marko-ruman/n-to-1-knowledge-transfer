"""Tier-1 exact-DP Stochastic Gridworld MDP and candidate Q-function generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


# Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}


@dataclass
class GridworldSpec:
    """Specification for a stochastic Four-Rooms / Gridworld MDP."""

    height: int = 7
    width: int = 7
    start_pos: tuple[int, int] = (5, 1)
    goal_pos: tuple[int, int] = (1, 5)
    hazard_pos: tuple[int, int] | None = (3, 5)
    walls: tuple[tuple[int, int], ...] = (
        (0, 3),
        (2, 3),
        (3, 3),
        (4, 3),
        (6, 3),
        (3, 0),
        (3, 2),
        (3, 4),
    )
    slip_prob: float = 0.15
    action_perm: tuple[int, int, int, int] = (0, 1, 2, 3)
    goal_reward: float = 10.0
    hazard_reward: float = -10.0
    step_penalty: float = -0.1
    max_steps: int = 100


class StochasticGridworldMDP:
    """Exact tabular MDP with analytic Bellman & policy-evaluation solvers."""

    def __init__(self, spec: GridworldSpec | None = None, seed: int = 0) -> None:
        self.spec = spec or GridworldSpec()
        self.rng = np.random.default_rng(seed)
        self.H = self.spec.height
        self.W = self.spec.width
        self.num_states = self.H * self.W
        self.num_actions = 4
        self.wall_set = set(self.spec.walls)

        self.P = np.zeros((self.num_states, self.num_actions, self.num_states), dtype=np.float64)
        self.R = np.zeros((self.num_states, self.num_actions, self.num_states), dtype=np.float64)
        self.done_mask = np.zeros(self.num_states, dtype=bool)
        self._build_matrices()
        self.cdf = np.cumsum(self.P, axis=2)

        self.state = self.pos_to_state(self.spec.start_pos)
        self.steps = 0

    def pos_to_state(self, pos: tuple[int, int]) -> int:
        return pos[0] * self.W + pos[1]

    def state_to_pos(self, state: int) -> tuple[int, int]:
        return divmod(state, self.W)

    def _move(self, pos: tuple[int, int], action: int) -> tuple[int, int]:
        dr, dc = ACTION_DELTAS[action]
        nr = int(np.clip(pos[0] + dr, 0, self.H - 1))
        nc = int(np.clip(pos[1] + dc, 0, self.W - 1))
        if (nr, nc) in self.wall_set:
            return pos
        return (nr, nc)

    def _build_matrices(self) -> None:
        goal_s = self.pos_to_state(self.spec.goal_pos)
        self.done_mask[goal_s] = True
        hazard_s = self.pos_to_state(self.spec.hazard_pos) if self.spec.hazard_pos is not None else None
        if hazard_s is not None:
            self.done_mask[hazard_s] = True

        for s in range(self.num_states):
            pos = self.state_to_pos(s)
            if self.done_mask[s] or pos in self.wall_set:
                self.P[s, :, s] = 1.0
                self.R[s, :, s] = 0.0
                continue

            for a in range(self.num_actions):
                intended = self.spec.action_perm[a]
                perp1 = (intended + 1) % 4
                perp2 = (intended + 3) % 4
                outcomes = [
                    (intended, 1.0 - self.spec.slip_prob),
                    (perp1, 0.5 * self.spec.slip_prob),
                    (perp2, 0.5 * self.spec.slip_prob),
                ]
                for actual_a, prob in outcomes:
                    next_pos = self._move(pos, actual_a)
                    ns = self.pos_to_state(next_pos)
                    self.P[s, a, ns] += prob
                    if ns == goal_s:
                        rew = self.spec.goal_reward
                    elif hazard_s is not None and ns == hazard_s:
                        rew = self.spec.hazard_reward
                    else:
                        rew = self.spec.step_penalty
                    self.R[s, a, ns] = rew

    def reset(self, start_random: bool = False) -> int:
        if start_random:
            valid = [
                s
                for s in range(self.num_states)
                if not self.done_mask[s] and self.state_to_pos(s) not in self.wall_set
            ]
            self.state = int(self.rng.choice(valid))
        else:
            self.state = self.pos_to_state(self.spec.start_pos)
        self.steps = 0
        return self.state

    def step(self, action: int) -> tuple[int, float, bool]:
        ns = int(np.searchsorted(self.cdf[self.state, action], float(self.rng.random()), side="right"))
        if ns >= self.num_states:
            ns = self.num_states - 1
        rew = float(self.R[self.state, action, ns])
        term = bool(self.done_mask[ns])
        self.steps += 1
        trunc = self.steps >= self.spec.max_steps
        self.state = ns
        return ns, rew, term or trunc

    def expected_rewards(self) -> np.ndarray:
        """Return E[R(s, a, s')] of shape [S, A]."""
        return np.sum(self.P * self.R, axis=2)

    def solve_optimal_q(self, gamma: float = 0.95, tol: float = 1e-11, max_iter: int = 5000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact value iteration returning (Q_star, V_star, pi_star)."""
        r_sa = self.expected_rewards()
        non_term = (~self.done_mask).astype(np.float64)
        V = np.zeros(self.num_states, dtype=np.float64)
        Q = np.zeros((self.num_states, self.num_actions), dtype=np.float64)
        for _ in range(max_iter):
            # Future value masked on terminal next states
            v_next = V * non_term
            Q_new = r_sa + gamma * np.einsum("sak,k->sa", self.P, v_next)
            Q_new[self.done_mask, :] = 0.0
            V_new = np.max(Q_new, axis=1)
            if np.max(np.abs(Q_new - Q)) < tol:
                Q = Q_new
                V = V_new
                break
            Q = Q_new
            V = V_new
        pi_star = np.argmax(Q, axis=1)
        return Q, V, pi_star

    def evaluate_policy_q(self, policy: np.ndarray, gamma: float = 0.95) -> np.ndarray:
        """Exact linear-system solution for Q^pi(s, a) of a deterministic policy."""
        S, A = self.num_states, self.num_actions
        non_term = (~self.done_mask).astype(np.float64)
        P_pi = np.zeros((S, S), dtype=np.float64)
        r_pi = np.zeros(S, dtype=np.float64)
        r_sa = self.expected_rewards()
        for s in range(S):
            if self.done_mask[s]:
                continue
            a = int(policy[s])
            P_pi[s, :] = self.P[s, a, :] * non_term
            r_pi[s] = r_sa[s, a]
        V_pi = np.linalg.solve(np.eye(S) - gamma * P_pi, r_pi)
        V_pi[self.done_mask] = 0.0
        Q_pi = r_sa + gamma * np.einsum("sak,k->sa", self.P, V_pi * non_term)
        Q_pi[self.done_mask, :] = 0.0
        return Q_pi

    def bellman_pi_error(self, Q: np.ndarray, gamma: float = 0.95) -> np.ndarray:
        """Exact policy-evaluation Bellman error for greedy policy pi_Q."""
        pi_q = np.argmax(Q, axis=1)
        v_q = Q[np.arange(self.num_states), pi_q]
        non_term = (~self.done_mask).astype(np.float64)
        r_sa = self.expected_rewards()
        target = r_sa + gamma * np.einsum("sak,k->sa", self.P, v_q * non_term)
        err = Q - target
        err[self.done_mask, :] = 0.0
        return err

    def compute_exact_errors(self, Q: np.ndarray, gamma: float = 0.95) -> dict[str, np.ndarray]:
        """Return exact Q - Q^{pi_Q}, Q - Q^*, and exact Bellman error."""
        Q_star, _, _ = self.solve_optimal_q(gamma=gamma)
        pi_q = np.argmax(Q, axis=1)
        Q_pi_q = self.evaluate_policy_q(pi_q, gamma=gamma)
        return {
            "Q_star": Q_star,
            "Q_pi": Q_pi_q,
            "delta_pi": Q - Q_pi_q,
            "delta_star": Q - Q_star,
            "bellman_err": self.bellman_pi_error(Q, gamma=gamma),
        }

    def exact_l_step_expected_value_error(
        self, Q: np.ndarray, s0: int, L: int, gamma: float = 0.95
    ) -> float:
        """Compute exact E_{d_L^{pi_Q}}[sum_{j=0}^{L-1} gamma^j eps(Q; s_j, pi_Q(s_j))]."""
        pi_q = np.argmax(Q, axis=1)
        err_sa = self.bellman_pi_error(Q, gamma=gamma)
        err_pi = err_sa[np.arange(self.num_states), pi_q]
        non_term = (~self.done_mask).astype(np.float64)

        P_pi = np.zeros((self.num_states, self.num_states), dtype=np.float64)
        for s in range(self.num_states):
            if not self.done_mask[s]:
                P_pi[s, :] = self.P[s, int(pi_q[s]), :] * non_term

        dist = np.zeros(self.num_states, dtype=np.float64)
        dist[s0] = 1.0 if not self.done_mask[s0] else 0.0
        total = 0.0
        for j in range(L):
            total += (gamma**j) * float(np.dot(dist, err_pi))
            dist = dist @ P_pi
        return total

    # ---- Candidate Builders ----

    def make_optimal_q(self, gamma: float = 0.95) -> np.ndarray:
        Q_star, _, _ = self.solve_optimal_q(gamma=gamma)
        return Q_star

    def make_partial_q(
        self, gamma: float = 0.95, episodes: int = 25, alpha: float = 0.25, eps: float = 0.35, seed: int = 0
    ) -> np.ndarray:
        """Partially trained Q-table via short tabular Q-learning run."""
        rng = np.random.default_rng(seed)
        Q = rng.normal(0.0, 0.05, size=(self.num_states, self.num_actions))
        Q[self.done_mask, :] = 0.0
        for _ in range(episodes):
            s = self.reset(start_random=True)
            done = False
            while not done:
                if rng.random() < eps:
                    a = int(rng.integers(self.num_actions))
                else:
                    a = int(np.argmax(Q[s]))
                ns = int(np.searchsorted(self.cdf[s, a], float(rng.random()), side="right"))
                if ns >= self.num_states:
                    ns = self.num_states - 1
                r = float(self.R[s, a, ns])
                term = bool(self.done_mask[ns])
                target = r + (0.0 if term else gamma * float(np.max(Q[ns])))
                Q[s, a] += alpha * (target - Q[s, a])
                s = ns
                done = term or (self.steps >= self.spec.max_steps)
                self.steps += 1
        return Q

    def make_random_q(self, scale: float = 1.0, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        Q = rng.normal(0.0, scale, size=(self.num_states, self.num_actions))
        Q[self.done_mask, :] = 0.0
        return Q

    def make_bad_consistent_q(
        self,
        gamma: float = 0.95,
        bad_action: int = 2,
        margin: float = 1.0,
        policy: np.ndarray | None = None,
    ) -> np.ndarray:
        """Construct Q_Bad_Consistent: exact Q^{pi_bad} on greedy action, strictly lower off-greedy.

        Guarantees zero greedy Bellman error everywhere while inducing terrible policy pi_bad.
        """
        if policy is None:
            # Oscillate or walk into wall/away from goal (if hazard exists, steer toward it or wall)
            policy = np.full(self.num_states, bad_action, dtype=np.int64)
            # Even worse: pick action that minimizes optimal Q* at each state!
            Q_star, _, _ = self.solve_optimal_q(gamma=gamma)
            policy = np.argmin(Q_star, axis=1)

        Q_pi = self.evaluate_policy_q(policy, gamma=gamma)
        Q = np.zeros_like(Q_pi)
        for s in range(self.num_states):
            if self.done_mask[s]:
                continue
            a_bad = int(policy[s])
            v_bad = Q_pi[s, a_bad]
            Q[s, :] = v_bad - margin
            Q[s, a_bad] = v_bad
        return Q

    def make_overoptimistic_q(self, base_q: np.ndarray, bias: float = 50.0) -> np.ndarray:
        """Add constant positive hallucination bias +B to non-terminal states."""
        Q = base_q.copy()
        Q[~self.done_mask, :] += bias
        return Q

    def evaluate_greedy_return(self, Q: np.ndarray, gamma: float = 0.95, n_episodes: int = 20, seed: int = 0) -> float:
        """Monte-Carlo undiscounted episodic return under greedy policy pi_Q."""
        rng = np.random.default_rng(seed)
        returns = []
        for _ in range(n_episodes):
            s = self.pos_to_state(self.spec.start_pos)
            ep_ret = 0.0
            for t in range(self.spec.max_steps):
                a = int(np.argmax(Q[s]))
                ns = int(np.searchsorted(self.cdf[s, a], float(rng.random()), side="right"))
                if ns >= self.num_states:
                    ns = self.num_states - 1
                r = float(self.R[s, a, ns])
                ep_ret += r
                s = ns
                if self.done_mask[s]:
                    break
            returns.append(ep_ret)
        return float(np.mean(returns))


class SwitchingTabularEnv:
    """Non-stationary tabular environment cycling across a list of StochasticGridworldMDPs."""

    def __init__(self, mdps: Sequence[StochasticGridworldMDP], switch_every_episodes: int = 15) -> None:
        self.mdps = list(mdps)
        self.switch_every_episodes = switch_every_episodes
        self.episode_idx = 0
        self.active_idx = 0

    @property
    def active_mdp(self) -> StochasticGridworldMDP:
        return self.mdps[self.active_idx]

    def reset(self) -> int:
        self.active_idx = (self.episode_idx // self.switch_every_episodes) % len(self.mdps)
        self.episode_idx += 1
        return self.active_mdp.reset(start_random=False)

    def step(self, action: int) -> tuple[int, float, bool]:
        return self.active_mdp.step(action)
