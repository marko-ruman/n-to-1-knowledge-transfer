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


def build_selector(name: str, config: SelectionConfig, **kwargs: Any) -> BaseSelector:
    """Factory function for constructing any selector by canonical name."""
    registry: dict[str, type[BaseSelector]] = {
        "naive_td": NaiveTDSelector,
        "model_only": ModelErrorOnlySelector,
        "sliding_bandit": SlidingBanditSelector,
        "value_error": ValueErrorSelector,
        "model_return": ModelReturnSelector,
        "value_aware_lcb": ValueAwareLCBSelector,
        "oracle": OracleSelector,
        "fixed": FixedSelector,
    }
    key = name.lower()
    if key not in registry:
        raise ValueError(f"Unknown selector '{name}'. Available: {sorted(registry)}")
    return registry[key](config, **kwargs)
