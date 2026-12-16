"""Transfer metrics (JI, LSI), rliable IQM, stratified bootstrap CIs, and significance tests."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats


def jumpstart_improvement(p_target_0: float, p_base_0: float, p_base_max: float) -> float:
    """Eq. (5): Normalized initial performance boost over baseline."""
    denom = float(p_base_max) - float(p_base_0)
    if abs(denom) < 1e-12:
        return 0.0
    return (float(p_target_0) - float(p_base_0)) / denom


def learning_speed_improvement(c_base: float, c_target: float) -> float:
    """Eq. (6): Fractional reduction in steps/episodes to reach threshold P*."""
    if abs(float(c_base)) < 1e-12:
        return 0.0
    return (float(c_base) - float(c_target)) / float(c_base)


def time_to_threshold(curve: Sequence[float], threshold: float) -> int | None:
    """Return 1-indexed episode/step where moving-average curve first reaches threshold."""
    for idx, val in enumerate(curve):
        if val >= threshold:
            return idx + 1
    return None


def interquartile_mean(values: Sequence[float]) -> float:
    """IQM (trimmed mean over middle 50% of values, Agarwal et al. NeurIPS 2021)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    if n == 0:
        return 0.0
    if n < 4:
        return float(np.mean(arr))
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    if hi <= lo:
        return float(np.mean(arr))
    return float(np.mean(arr[lo:hi]))


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: str = "mean",
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Compute point estimate and bootstrap CI (mean or IQM) across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"estimate": 0.0, "ci_low": 0.0, "ci_high": 0.0, "std": 0.0}
    fn = interquartile_mean if stat_fn == "iqm" else np.mean
    est = float(fn(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if arr.size == 1:
        return {"estimate": est, "ci_low": est, "ci_high": est, "std": 0.0}

    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=np.float64)
    n = len(arr)
    for b in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        boot[b] = float(fn(sample))
    ci_low = float(np.quantile(boot, alpha / 2.0))
    ci_high = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return {"estimate": est, "ci_low": ci_low, "ci_high": ci_high, "std": std}


def bootstrap_curve_ci(
    curves: np.ndarray,
    stat_fn: str = "mean",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute [T] estimate, ci_low, ci_high across [n_seeds, T] curves."""
    arr = np.asarray(curves, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D [n_seeds, T] array, got {arr.shape}")
    n_seeds, T = arr.shape
    fn = interquartile_mean if stat_fn == "iqm" else np.mean

    est = np.array([fn(arr[:, t]) for t in range(T)], dtype=np.float64)
    if n_seeds <= 1:
        return est, est.copy(), est.copy()

    rng = np.random.default_rng(seed)
    boot = np.empty((n_resamples, T), dtype=np.float64)
    for b in range(n_resamples):
        idxs = rng.integers(0, n_seeds, size=n_seeds)
        sub = arr[idxs]
        if stat_fn == "mean":
            boot[b] = np.mean(sub, axis=0)
        else:
            boot[b] = np.array([interquartile_mean(sub[:, t]) for t in range(T)], dtype=np.float64)
    lo = np.quantile(boot, alpha / 2.0, axis=0)
    hi = np.quantile(boot, 1.0 - alpha / 2.0, axis=0)
    return est, lo, hi


def paired_significance_test(a: Sequence[float], b: Sequence[float]) -> dict[str, float]:
    """Compare two multi-seed vectors using Mann-Whitney U and Welch's t-test."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if len(arr_a) < 2 or len(arr_b) < 2:
        return {"mann_whitney_p": 1.0, "welch_t_p": 1.0}
    if np.allclose(arr_a, arr_b):
        return {"mann_whitney_p": 1.0, "welch_t_p": 1.0}
    u_res = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
    t_res = stats.ttest_ind(arr_a, arr_b, equal_var=False)
    return {
        "mann_whitney_p": float(u_res.pvalue),
        "welch_t_p": float(t_res.pvalue),
    }
