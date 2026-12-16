"""Publication-quality plotting utilities with 95% bootstrap confidence bands."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from n_to_1.evaluation.metrics import bootstrap_ci, bootstrap_curve_ci


PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
]


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "figure.dpi": 150,
        }
    )


def plot_theorem1_verification(
    horizons: Sequence[int],
    err_vs_pi_mean: Sequence[float],
    err_vs_pi_std: Sequence[float],
    err_vs_star_mean: Sequence[float],
    err_vs_star_std: Sequence[float],
    save_path: str | Path,
) -> None:
    """Plot |Delta_hat_L - Delta^{pi_Q}| vs |Delta_hat_L - Delta^*| over rollout horizon L."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    h = np.asarray(horizons)
    m_pi, s_pi = np.asarray(err_vs_pi_mean), np.asarray(err_vs_pi_std)
    m_st, s_st = np.asarray(err_vs_star_mean), np.asarray(err_vs_star_std)

    ax.plot(h, m_pi, marker="o", lw=2.0, color="#2ca02c", label=r"$|\hat{\Delta}_L - (Q - Q^{\pi_Q})|$ (Exact Theory)")
    ax.fill_between(h, np.maximum(0.0, m_pi - s_pi), m_pi + s_pi, color="#2ca02c", alpha=0.18)

    ax.plot(h, m_st, marker="s", lw=2.0, ls="--", color="#d62728", label=r"$|\hat{\Delta}_L - (Q - Q^*)|$ (Paper's $Q^*$ Claim)")
    ax.fill_between(h, np.maximum(0.0, m_st - s_st), m_st + s_st, color="#d62728", alpha=0.15)

    ax.set_xlabel("Rollout Horizon $L$")
    ax.set_ylabel("Mean Absolute Approximation Error")
    ax.set_title("Empirical Verification of Corrected Theorem 1 ($Q^{\\pi_Q}$ vs. $Q^*$)")
    ax.legend(frameon=True)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_method_bars(
    results_by_method: Mapping[str, Sequence[float]],
    ylabel: str,
    title: str,
    save_path: str | Path,
    stat_fn: str = "mean",
) -> None:
    """Plot bar chart with 95% bootstrap confidence intervals across seeds."""
    _setup_style()
    names = list(results_by_method.keys())
    stats = [bootstrap_ci(results_by_method[k], stat_fn=stat_fn) for k in names]
    ests = [s["estimate"] for s in stats]
    err_lo = [max(0.0, s["estimate"] - s["ci_low"]) for s in stats]
    err_hi = [max(0.0, s["ci_high"] - s["estimate"]) for s in stats]

    fig, ax = plt.subplots(figsize=(max(6.8, 0.9 * len(names)), 4.2))
    x = np.arange(len(names))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(names))]
    ax.bar(x, ests, yerr=[err_lo, err_hi], capsize=4, color=colors, alpha=0.88, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_curves_with_ci(
    curves_by_method: Mapping[str, np.ndarray],
    xlabel: str,
    ylabel: str,
    title: str,
    save_path: str | Path,
    switch_episodes: Sequence[int] | None = None,
    stat_fn: str = "mean",
) -> None:
    """Plot multi-seed learning or adaptation curves with 95% bootstrap CI shading."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for i, (name, arr) in enumerate(curves_by_method.items()):
        est, lo, hi = bootstrap_curve_ci(arr, stat_fn=stat_fn)
        x = np.arange(1, len(est) + 1)
        c = PALETTE[i % len(PALETTE)]
        ax.plot(x, est, lw=1.9, color=c, label=name)
        ax.fill_between(x, lo, hi, color=c, alpha=0.16)

    if switch_episodes:
        for sw in switch_episodes:
            ax.axvline(sw, color="gray", ls=":", lw=1.0, alpha=0.7)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_bootstrapping_with_switches(
    curves_by_method: Mapping[str, np.ndarray],
    q0_fraction_curve: np.ndarray,
    title: str,
    save_path: str | Path,
) -> None:
    """Dual-axis plot for Exp 3 showing episodic return and fraction of Q_0 selections."""
    _setup_style()
    fig, ax1 = plt.subplots(figsize=(7.8, 4.5))
    for i, (name, arr) in enumerate(curves_by_method.items()):
        est, lo, hi = bootstrap_curve_ci(arr, stat_fn="mean")
        x = np.arange(1, len(est) + 1)
        c = PALETTE[i % len(PALETTE)]
        ax1.plot(x, est, lw=1.9, color=c, label=name)
        ax1.fill_between(x, lo, hi, color=c, alpha=0.15)

    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode Return")
    ax1.set_title(title)

    ax2 = ax1.twinx()
    q0_est, q0_lo, q0_hi = bootstrap_curve_ci(q0_fraction_curve, stat_fn="mean")
    x = np.arange(1, len(q0_est) + 1)
    ax2.plot(x, q0_est, color="#bcbd22", lw=2.0, ls="-.", label=r"$Q_0$ Selection Fraction (LCB)")
    ax2.fill_between(x, q0_lo, q0_hi, color="#bcbd22", alpha=0.14)
    ax2.set_ylabel(r"Fraction Selecting $Q_0$ (vs $Q_{\mathrm{Partial}}$)")
    ax2.set_ylim(-0.05, 1.05)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", frameon=True)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_heatmap(
    x_values: Sequence[float],
    y_values: Sequence[float],
    grid_values: np.ndarray,
    xlabel: str,
    ylabel: str,
    cbar_label: str,
    title: str,
    save_path: str | Path,
) -> None:
    """Plot 2D sensitivity heatmap (e.g., Horizon L x Model Noise)."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    im = ax.imshow(grid_values, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(np.arange(len(x_values)))
    ax.set_xticklabels([str(v) for v in x_values])
    ax.set_yticks(np.arange(len(y_values)))
    ax.set_yticklabels([str(v) for v in y_values])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    for r in range(len(y_values)):
        for c in range(len(x_values)):
            ax.text(c, r, f"{grid_values[r, c]:.2f}", ha="center", va="center", color="white", fontsize=8)

    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
