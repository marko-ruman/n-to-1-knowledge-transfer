"""Core data structures and configuration types for N-to-1 Q-function selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable


@dataclass
class Transition:
    """Single MDP transition (s_t, a_t, r_t, s_{t+1}, done_t)."""

    state: Any
    action: int
    reward: float
    next_state: Any
    done: bool = False
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class SelectionConfig:
    """Unified configuration for rollout evaluation and all Q-function selectors.

    Rollout horizon `horizon_L` is completely unconstrained (any L >= 1).
    """

    horizon_L: int = 20
    batch_M: int = 3
    gamma: float = 0.99
    w_M: float = 1.0
    w_s: float = 1.0
    w_r: float = 1.0
    w_d: float = 1.0
    beta: float = 1.25
    coupled: bool = True
    scale_model_penalty: bool = True
    error_mode: Literal["signed_abs", "l1_sum"] = "signed_abs"
    rollout_start: Literal["s_k", "s_next"] = "s_k"
    select_every_k: int = 1
    use_g_boot_in_lcb: bool = False
    truncation_corrected_value_error: bool = False
    bandit_window: int = 50
    bandit_c: float = 1.0
    top_k_filter: int = 2
    filter_eps_tol: float | None = None
    bpr_sigma: float = 1.0
    bpr_min_belief: float = 0.02
    jsrl_init_horizon: int = 200
    jsrl_horizon_step: int = 25
    jsrl_eval_episodes: int = 10
    jsrl_tol: float = 0.05
    use_bf16: bool = False

    def __post_init__(self) -> None:
        if self.horizon_L < 1:
            raise ValueError(f"horizon_L must be >= 1, got {self.horizon_L}")
        if self.batch_M < 1:
            raise ValueError(f"batch_M must be >= 1, got {self.batch_M}")
        if not (0.0 <= self.gamma < 1.0):
            raise ValueError(f"gamma must be in [0, 1), got {self.gamma}")
        if self.error_mode not in ("signed_abs", "l1_sum"):
            raise ValueError(f"Invalid error_mode: {self.error_mode}")
        if self.rollout_start not in ("s_k", "s_next"):
            raise ValueError(f"Invalid rollout_start: {self.rollout_start}")
        if self.select_every_k < 1:
            raise ValueError(f"select_every_k must be >= 1, got {self.select_every_k}")


@runtime_checkable
class TabularModelProtocol(Protocol):
    """Protocol for tabular world models."""

    def expected_step(self, state: int, action: int) -> tuple[Any, float, float]:
        """Return (next_state_or_dist, expected_reward, expected_done)."""
        ...

    def rollout_step(self, state: int, action: int) -> tuple[int, float, float]:
        """Advance one rollout step and return (next_state, reward, done_prob)."""
        ...

    def one_step_error(
        self, state: int, action: int, reward: float, next_state: int, done: bool
    ) -> tuple[float, float, float]:
        """Return decomposed (eps_s, eps_r, eps_d)."""
        ...


@dataclass
class CandidateSkill:
    """Pairs a candidate Q-function with its associated environment model H_i."""

    name: str
    q_fn: Any
    env_model: Any = None
    is_trainable: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateDiagnostics:
    """Per-candidate metrics computed over the M recent transitions."""

    name: str
    index: int
    td_1step: float
    eps_s: float
    eps_r: float
    eps_d: float
    eps_m: float
    delta_raw: float
    delta_corrected: float
    delta_signed_mean: float
    delta_l1: float
    q_val: float
    g_pure: float
    g_boot: float
    trunc_denom_mean: float
    score: float = 0.0
    model_used: str = ""


@dataclass
class SelectionResult:
    """Output of a single selection decision."""

    selected_index: int
    selected_name: str
    selector_name: str
    diagnostics: list[CandidateDiagnostics]
    best_model_index: int | None = None
