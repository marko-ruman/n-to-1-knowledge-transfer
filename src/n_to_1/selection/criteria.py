"""Q-function selection criteria (8 methods + unified factory)."""

from __future__ import annotations

from collections import deque
from typing import Any, Callable, Sequence

import numpy as np
import torch

from n_to_1.selection.rollout_engine import evaluate_candidates
from n_to_1.types import CandidateDiagnostics, CandidateSkill, SelectionConfig, SelectionResult, Transition


class BaseSelector:
    """Base interface for all Q-function selectors."""

    name: str = "base"

    def __init__(self, config: SelectionConfig, seed: int = 0) -> None:
        self.config = config
        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._last_result: SelectionResult | None = None

    def _random_argmin(self, values: Sequence[float], tol: float = 1e-9) -> int:
        arr = np.asarray(values, dtype=np.float64)
        min_v = float(np.min(arr))
        ties = np.flatnonzero(arr <= min_v + tol)
        return int(self._rng.choice(ties))

    def _random_argmax(self, values: Sequence[float], tol: float = 1e-9) -> int:
        arr = np.asarray(values, dtype=np.float64)
        max_v = float(np.max(arr))
        ties = np.flatnonzero(arr >= max_v - tol)
        return int(self._rng.choice(ties))

    def reset(self) -> None:
        self._step_count = 0
        self._last_result = None

    def observe_reward(self, selected_index: int, reward: float, done: bool = False) -> None:
        """Optional feedback hook for bandit / return-tracking selectors."""

    def select(
        self,
        candidates: Sequence[CandidateSkill],
        transitions: Sequence[Transition],
        device: torch.device | str | None = None,
        override_model: Any = None,
        oracle_index: int | None = None,
        force: bool = False,
    ) -> SelectionResult:
        """Select a candidate Q-function index given recent transitions."""
        if (
            not force
            and self._last_result is not None
            and (self._step_count % self.config.select_every_k != 0)
        ):
            self._step_count += 1
            return self._last_result

        result = self._select_impl(
            candidates=candidates,
            transitions=transitions,
            device=device,
            override_model=override_model,
            oracle_index=oracle_index,
        )
        self._last_result = result
        self._step_count += 1
        return result

    def _select_impl(
        self,
        candidates: Sequence[CandidateSkill],
        transitions: Sequence[Transition],
        device: torch.device | str | None = None,
        override_model: Any = None,
        oracle_index: int | None = None,
    ) -> SelectionResult:
        raise NotImplementedError

    def _empty_diagnostics(self, candidates: Sequence[CandidateSkill]) -> list[CandidateDiagnostics]:
        return [
            CandidateDiagnostics(
                name=c.name,
                index=i,
                td_1step=0.0,
                eps_s=0.0,
                eps_r=0.0,
                eps_d=0.0,
                eps_m=0.0,
                delta_raw=0.0,
                delta_corrected=0.0,
                delta_signed_mean=0.0,
                delta_l1=0.0,
                q_val=0.0,
                g_pure=0.0,
                g_boot=0.0,
                trunc_denom_mean=1.0,
            )
            for i, c in enumerate(candidates)
        ]


class NaiveTDSelector(BaseSelector):
    """Paper Section III-B baseline: minimizes 1-step real TD error."""

    name = "naive_td"

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags, best_model_idx = evaluate_candidates(
            candidates, transitions, self.config, device=device, override_model=override_model, skip_rollouts=True
        )
        for d in diags:
            d.score = -d.td_1step
        best_idx = self._random_argmin([d.td_1step for d in diags])
        return SelectionResult(
            selected_index=best_idx,
            selected_name=candidates[best_idx].name,
            selector_name=self.name,
            diagnostics=diags,
            best_model_index=best_model_idx,
        )


class ModelErrorOnlySelector(BaseSelector):
    """Ablation baseline: minimizes 1-step model prediction error eps_M only."""

    name = "model_only"

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags, best_model_idx = evaluate_candidates(
            candidates, transitions, self.config, device=device, override_model=override_model, skip_rollouts=True
        )
        for d in diags:
            d.score = -d.eps_m
        best_idx = self._random_argmin([d.eps_m for d in diags])
        return SelectionResult(
            selected_index=best_idx,
            selected_name=candidates[best_idx].name,
            selector_name=self.name,
            diagnostics=diags,
            best_model_index=best_model_idx,
        )


class SlidingBanditSelector(BaseSelector):
    """Model-free global sliding-window UCB (Garivier & Moulines, 2008 SW-UCB).

    Maintains a single global FIFO window of the last `bandit_window` transitions
    across all arms so stale rewards from inactive tasks expire automatically.
    """

    name = "sliding_bandit"

    def __init__(self, config: SelectionConfig, seed: int = 0) -> None:
        super().__init__(config, seed=seed)
        self._window: deque[tuple[int, float]] = deque(maxlen=self.config.bandit_window)
        self._total_pulls: int = 0

    def reset(self) -> None:
        super().reset()
        self._window.clear()
        self._total_pulls = 0

    def observe_reward(self, selected_index: int, reward: float, done: bool = False) -> None:
        self._window.append((int(selected_index), float(reward)))
        self._total_pulls += 1

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags = self._empty_diagnostics(candidates)
        n = len(candidates)
        counts = [0] * n
        sums = [0.0] * n
        for arm_idx, rew in self._window:
            if 0 <= arm_idx < n:
                counts[arm_idx] += 1
                sums[arm_idx] += rew

        # Pull any arm absent from (or expired out of) the global window first
        untried = [i for i in range(n) if counts[i] == 0]
        if untried:
            pick = int(self._rng.choice(untried))
            diags[pick].score = float("inf")
            return SelectionResult(
                selected_index=pick,
                selected_name=candidates[pick].name,
                selector_name=self.name,
                diagnostics=diags,
            )

        total_w = sum(counts)
        ucb_scores = []
        for i in range(n):
            mean_r = sums[i] / counts[i]
            bonus = self.config.bandit_c * float(np.sqrt(np.log(max(total_w, 1) + 1.0) / counts[i]))
            score = mean_r + bonus
            diags[i].score = score
            ucb_scores.append(score)

        best_idx = self._random_argmax(ucb_scores)
        return SelectionResult(
            selected_index=best_idx,
            selected_name=candidates[best_idx].name,
            selector_name=self.name,
            diagnostics=diags,
        )


class ValueErrorSelector(BaseSelector):
    """Fixed Paper Eq. (11): minimizes |Delta_L| + w_M * eps_M."""

    name = "value_error"

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags, best_model_idx = evaluate_candidates(
            candidates, transitions, self.config, device=device, override_model=override_model, skip_rollouts=False
        )
        losses = []
        for d in diags:
            delta_term = d.delta_corrected if self.config.truncation_corrected_value_error else d.delta_raw
            loss = delta_term + self.config.w_M * d.eps_m
            d.score = -loss
            losses.append(loss)
        best_idx = self._random_argmin(losses)
        return SelectionResult(
            selected_index=best_idx,
            selected_name=candidates[best_idx].name,
            selector_name=self.name,
            diagnostics=diags,
            best_model_index=best_model_idx,
        )


class ModelReturnSelector(BaseSelector):
    """Direct L-step model-based return: maximizes G_boot - w_M * eps_M."""

    name = "model_return"

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags, best_model_idx = evaluate_candidates(
            candidates, transitions, self.config, device=device, override_model=override_model, skip_rollouts=False
        )
        scores = []
        for d in diags:
            score = d.g_boot - self.config.w_M * d.eps_m
            d.score = score
            scores.append(score)
        best_idx = self._random_argmax(scores)
        return SelectionResult(
            selected_index=best_idx,
            selected_name=candidates[best_idx].name,
            selector_name=self.name,
            diagnostics=diags,
            best_model_index=best_model_idx,
        )


class ValueAwareLCBSelector(BaseSelector):
    """Proposed truncation-corrected Value-Aware Lower-Confidence-Bound selector.

    Maximizes:
        max_a Q_i(s, a) - beta * (|Delta_L| / (1 - alive_L * gamma^L)) - w_M * eps_M
    or (when use_g_boot_in_lcb=True):
        G_boot - max(beta - 1, 0) * (|Delta_L| / (1 - alive_L * gamma^L)) - w_M * eps_M
    """

    name = "value_aware_lcb"

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags, best_model_idx = evaluate_candidates(
            candidates, transitions, self.config, device=device, override_model=override_model, skip_rollouts=False
        )
        min_eps_m = min(d.eps_m for d in diags)
        scores = []
        for d in diags:
            if self.config.scale_model_penalty:
                excess_eps = max(0.0, d.eps_m - min_eps_m)
                model_pen = self.config.w_M * (1.0 + abs(d.q_val)) * excess_eps
            else:
                model_pen = self.config.w_M * d.eps_m
            if self.config.use_g_boot_in_lcb:
                pessimism = max(self.config.beta - 1.0, 0.0) * d.delta_corrected
                score = d.g_boot - pessimism - model_pen
            else:
                score = d.q_val - self.config.beta * d.delta_corrected - model_pen
            d.score = score
            scores.append(score)
        best_idx = self._random_argmax(scores)
        return SelectionResult(
            selected_index=best_idx,
            selected_name=candidates[best_idx].name,
            selector_name=self.name,
            diagnostics=diags,
            best_model_index=best_model_idx,
        )


class OracleSelector(BaseSelector):
    """Upper-bound baseline: always chooses the ground-truth optimal candidate."""

    name = "oracle"

    def __init__(
        self,
        config: SelectionConfig,
        oracle_fn: Callable[[Sequence[CandidateSkill]], int] | None = None,
        default_index: int = 0,
        seed: int = 0,
    ) -> None:
        super().__init__(config, seed=seed)
        self.oracle_fn = oracle_fn
        self.default_index = default_index

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags = self._empty_diagnostics(candidates)
        if oracle_index is not None:
            idx = int(oracle_index)
        elif self.oracle_fn is not None:
            idx = int(self.oracle_fn(candidates))
        else:
            idx = self.default_index
        diags[idx].score = 1.0
        return SelectionResult(
            selected_index=idx,
            selected_name=candidates[idx].name,
            selector_name=self.name,
            diagnostics=diags,
        )


class FixedSelector(BaseSelector):
    """Always selects a fixed candidate index (e.g., Q_Scratch lower bound)."""

    name = "fixed"

    def __init__(self, config: SelectionConfig, fixed_index: int = 0, label: str | None = None, seed: int = 0) -> None:
        super().__init__(config, seed=seed)
        self.fixed_index = fixed_index
        if label:
            self.name = label

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags = self._empty_diagnostics(candidates)
        idx = self.fixed_index
        diags[idx].score = 1.0
        return SelectionResult(
            selected_index=idx,
            selected_name=candidates[idx].name,
            selector_name=self.name,
            diagnostics=diags,
        )


class TwoStageValueAwareLCBSelector(BaseSelector):
    """Practical O(N + K*L) two-stage selector (Novotny Q6 / Straka #10).

    Stage 1: Cheap 1-step eps_M applicability check over all N candidates.
    Stage 2: L-step Value-Aware LCB rollouts only on surviving top-K candidates
             (with exact tie preservation so shared-model skills are never dropped).
    """

    name = "two_stage_lcb"

    def __init__(self, config: SelectionConfig, seed: int = 0) -> None:
        super().__init__(config, seed=seed)
        self.rollouts_executed: int = 0
        self.rollouts_total_possible: int = 0

    def reset(self) -> None:
        super().reset()
        self.rollouts_executed = 0
        self.rollouts_total_possible = 0

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        n = len(candidates)
        stage1_diags, best_model_idx = evaluate_candidates(
            candidates, transitions, self.config, device=device, override_model=override_model, skip_rollouts=True
        )
        min_eps_m = min(d.eps_m for d in stage1_diags)
        if self.config.filter_eps_tol is not None:
            cutoff = min_eps_m + float(self.config.filter_eps_tol)
        else:
            eps_vals = sorted(d.eps_m for d in stage1_diags)
            k_idx = min(len(eps_vals), max(1, int(self.config.top_k_filter))) - 1
            cutoff = eps_vals[k_idx]

        survivors = [i for i, d in enumerate(stage1_diags) if d.eps_m <= cutoff + 1e-6]
        if not survivors:
            survivors = [int(np.argmin([d.eps_m for d in stage1_diags]))]

        surv_cands = [candidates[i] for i in survivors]
        surv_diags, _ = evaluate_candidates(
            surv_cands, transitions, self.config, device=device, override_model=override_model, skip_rollouts=False
        )
        self.rollouts_executed += len(survivors)
        self.rollouts_total_possible += n

        # Initialize full diagnostics from Stage 1 (pruned candidates get strongly negative scores)
        full_diags = list(stage1_diags)
        for i, d in enumerate(full_diags):
            d.score = -1e9 - d.eps_m

        surv_scores: list[float] = []
        for orig_idx, d in zip(survivors, surv_diags):
            d.index = orig_idx
            if self.config.scale_model_penalty:
                excess_eps = max(0.0, d.eps_m - min_eps_m)
                model_pen = self.config.w_M * (1.0 + abs(d.q_val)) * excess_eps
            else:
                model_pen = self.config.w_M * d.eps_m
            if self.config.use_g_boot_in_lcb:
                pessimism = max(self.config.beta - 1.0, 0.0) * d.delta_corrected
                score = d.g_boot - pessimism - model_pen
            else:
                score = d.q_val - self.config.beta * d.delta_corrected - model_pen
            d.score = score
            full_diags[orig_idx] = d
            surv_scores.append(score)

        best_local = self._random_argmax(surv_scores)
        best_idx = survivors[best_local]
        return SelectionResult(
            selected_index=best_idx,
            selected_name=candidates[best_idx].name,
            selector_name=self.name,
            diagnostics=full_diags,
            best_model_index=best_model_idx,
        )


class BayesianPolicyReuseSelector(BaseSelector):
    """Model-free Bayesian Policy Reuse baseline (Rosman et al., 2016 BPR+ style)."""

    name = "bpr"

    def __init__(self, config: SelectionConfig, seed: int = 0) -> None:
        super().__init__(config, seed=seed)
        self._belief: np.ndarray | None = None
        self._arm_returns: dict[int, deque[float]] = {}
        self._recent_window: deque[float] = deque(maxlen=max(1, config.bandit_window))
        self._last_selected: int | None = None

    def reset(self) -> None:
        super().reset()
        self._belief = None
        self._arm_returns.clear()
        self._recent_window.clear()
        self._last_selected = None

    def observe_reward(self, selected_index: int, reward: float, done: bool = False) -> None:
        idx = int(selected_index)
        if idx not in self._arm_returns:
            self._arm_returns[idx] = deque(maxlen=max(50, self.config.bandit_window))
        r = float(reward)
        self._arm_returns[idx].append(r)
        self._recent_window.append(r)
        self._last_selected = idx

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags = self._empty_diagnostics(candidates)
        n = len(candidates)
        if self._belief is None or len(self._belief) != n:
            self._belief = np.full(n, 1.0 / n, dtype=np.float64)

        untried = [i for i in range(n) if len(self._arm_returns.get(i, ())) == 0]
        if untried:
            pick = int(self._rng.choice(untried))
            diags[pick].score = float("inf")
            return SelectionResult(
                selected_index=pick,
                selected_name=candidates[pick].name,
                selector_name=self.name,
                diagnostics=diags,
            )

        means = np.array([float(np.mean(self._arm_returns[i])) for i in range(n)], dtype=np.float64)
        counts = np.array([len(self._arm_returns[i]) for i in range(n)], dtype=np.float64)
        stds = np.array(
            [max(float(self.config.bpr_sigma), float(np.std(self._arm_returns[i])) + 1e-3) for i in range(n)],
            dtype=np.float64,
        )

        # Bayesian belief update over task-policy match given recent empirical reward
        r_bar = float(np.mean(self._recent_window)) if self._recent_window else float(np.mean(means))
        log_lik = -0.5 * ((r_bar - means) / stds) ** 2
        log_lik -= float(np.max(log_lik))
        lik = np.exp(log_lik)
        prior = np.maximum(self._belief, float(self.config.bpr_min_belief))
        post = prior * lik
        denom = float(np.sum(post))
        self._belief = post / denom if denom > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

        min_mu = float(np.min(means))
        total_n = float(np.sum(counts))
        scores = []
        for i in range(n):
            bonus = 0.05 * float(np.sqrt(np.log(max(total_n, 1.0) + 1.0) / counts[i]))
            score = float(self._belief[i]) * (means[i] - min_mu + 0.1) + bonus
            diags[i].score = score
            scores.append(score)

        best_idx = self._random_argmax(scores)
        return SelectionResult(
            selected_index=best_idx,
            selected_name=candidates[best_idx].name,
            selector_name=self.name,
            diagnostics=diags,
        )


class JSRLSelector(BaseSelector):
    """Jump-Start RL curriculum handover baseline (Uchendu et al., 2023).

    Uses `guide_index` for the first `current_horizon` steps of each episode, then
    switches to `explore_index`, shrinking `current_horizon` whenever episodic return
    matches or exceeds its moving best within tolerance.
    """

    name = "jsrl"

    def __init__(
        self,
        config: SelectionConfig,
        seed: int = 0,
        guide_index: int = 0,
        explore_index: int = 1,
    ) -> None:
        super().__init__(config, seed=seed)
        self.guide_index = int(guide_index)
        self.explore_index = int(explore_index)
        self.current_horizon = int(config.jsrl_init_horizon)
        self._step_in_ep: int = 0
        self._ep_return: float = 0.0
        self._ep_returns: list[float] = []
        self._best_eval_mean: float = -float("inf")

    def reset(self) -> None:
        super().reset()
        self.current_horizon = int(self.config.jsrl_init_horizon)
        self._step_in_ep = 0
        self._ep_return = 0.0
        self._ep_returns.clear()
        self._best_eval_mean = -float("inf")

    def observe_reward(self, selected_index: int, reward: float, done: bool = False) -> None:
        self._step_in_ep += 1
        self._ep_return += float(reward)
        if done:
            self._ep_returns.append(self._ep_return)
            self._step_in_ep = 0
            self._ep_return = 0.0
            ev_n = max(1, int(self.config.jsrl_eval_episodes))
            if len(self._ep_returns) % ev_n == 0:
                mean_r = float(np.mean(self._ep_returns[-ev_n:]))
                if self._best_eval_mean == -float("inf"):
                    self._best_eval_mean = mean_r
                elif mean_r >= self._best_eval_mean - abs(self._best_eval_mean) * float(self.config.jsrl_tol) - 0.5:
                    self._best_eval_mean = max(self._best_eval_mean, mean_r)
                    self.current_horizon = max(0, self.current_horizon - int(self.config.jsrl_horizon_step))

    def select(
        self,
        candidates: Sequence[CandidateSkill],
        transitions: Sequence[Transition],
        device: torch.device | str | None = None,
        override_model: Any = None,
        oracle_index: int | None = None,
        force: bool = False,
    ) -> SelectionResult:
        # Never cache across guide -> explore horizon boundary
        result = self._select_impl(
            candidates=candidates,
            transitions=transitions,
            device=device,
            override_model=override_model,
            oracle_index=oracle_index,
        )
        self._last_result = result
        self._step_count += 1
        return result

    def _select_impl(self, candidates, transitions, device=None, override_model=None, oracle_index=None):
        diags = self._empty_diagnostics(candidates)
        n = len(candidates)
        g_idx = min(max(0, self.guide_index), n - 1)
        e_idx = min(max(0, self.explore_index), n - 1)
        idx = g_idx if self._step_in_ep < self.current_horizon else e_idx
        diags[idx].score = 1.0
        return SelectionResult(
            selected_index=idx,
            selected_name=candidates[idx].name,
            selector_name=self.name,
            diagnostics=diags,
        )


def build_selector(name: str, config: SelectionConfig, **kwargs: Any) -> BaseSelector:
    """Factory function for constructing any selector by canonical name."""
    registry: dict[str, type[BaseSelector]] = {
        "naive_td": NaiveTDSelector,
        "model_only": ModelErrorOnlySelector,
        "sliding_bandit": SlidingBanditSelector,
        "bpr": BayesianPolicyReuseSelector,
        "jsrl": JSRLSelector,
        "value_error": ValueErrorSelector,
        "model_return": ModelReturnSelector,
        "value_aware_lcb": ValueAwareLCBSelector,
        "two_stage_lcb": TwoStageValueAwareLCBSelector,
        "oracle": OracleSelector,
        "fixed": FixedSelector,
    }
    key = name.lower()
    if key not in registry:
        raise ValueError(f"Unknown selector '{name}'. Available: {sorted(registry)}")
    return registry[key](config, **kwargs)
