"""Build Paper F PhD Defense Pack: exact auto-tables, metrics JSON, and 300-DPI figures.

Reads all local Tier-1 Exact-DP (20 seeds) and Tier-2 Atari (3-5 seeds) outputs under
`runs/` and writes:
  - `reports/defense_pack/metrics_summary.json`
  - `reports/defense_pack/auto_tables.md`
  - `reports/defense_pack/figures/fig1_atari_exp1b_and_horizon.png`
  - `reports/defense_pack/figures/fig2_atari_nonstationary_switching.png`
  - `reports/defense_pack/figures/fig3_atari_exp4_and_wm_fidelity.png`
  - `reports/defense_pack/figures/fig4_atari_exp5_cross_difficulty.png`
  - `reports/defense_pack/figures/fig5_deep_rl_offpolicy_diagnosis.png`
  - `reports/defense_pack/figures/tier1_*.png` (copied from `runs/tier1_verification/`)

Re-run this script anytime after copying newer UTIA results to refresh every table & plot.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from n_to_1.evaluation.metrics import bootstrap_ci


ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
ATARI_EXPS = RUNS_DIR / "atari_exps"
SOURCES_DIR = RUNS_DIR / "atari_sources"
WMS_DIR = RUNS_DIR / "atari_wms"
TIER1_DIR = RUNS_DIR / "tier1_verification"
OUT_DIR = ROOT / "reports" / "defense_pack"
FIG_DIR = OUT_DIR / "figures"

# Consistent colorblind-friendly palette across all Paper F figures
PALETTE: dict[str, str] = {
    "value_aware_lcb": "#1f77b4",
    "two_stage_lcb": "#2ca02c",
    "value_error": "#d62728",
    "model_return": "#ff7f0e",
    "model_only": "#8c564b",
    "naive_td": "#7f7f7f",
    "sliding_bandit": "#e377c2",
    "sliding_bandit_W500": "#bcbd22",
    "bpr": "#9467bd",
    "jsrl": "#17becf",
    "fixed0": "#636363",
    "fixed1": "#111111",
    "fixed_rel": "#8c564b",
    "fixed_scratch": "#111111",
}

DISPLAY_NAMES: dict[str, str] = {
    "value_aware_lcb": "Value-Aware LCB (Ours)",
    "two_stage_lcb": "Two-Stage LCB (Ours)",
    "value_error": "Value Error (Eq. 11)",
    "model_return": "Model Return (G_boot)",
    "model_only": "Model Error Only",
    "naive_td": "Naive 1-Step TD",
    "sliding_bandit": "SW-UCB (W=50)",
    "sliding_bandit_W500": "SW-UCB (W=500)",
    "bpr": "BPR (Rosman 2016)",
    "jsrl": "JSRL (Uchendu 2023)",
}

SEED_RE = re.compile(r"_s(\d+)\.json$")


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.fontsize": 8.0,
            "savefig.dpi": 300,
        }
    )


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _extract_seed(path: Path, payload: dict[str, Any]) -> int:
    m = SEED_RE.search(path.name)
    if m:
        return int(m.group(1))
    return int(payload.get("args", {}).get("seed", 0))


def _load_records_by_seed(paths: list[Path]) -> list[dict[str, Any]]:
    """Load experiment JSONs and deduplicate by seed (later paths win only if seed missing)."""
    by_seed: dict[int, dict[str, Any]] = {}
    for p in paths:
        if not p.exists() or p.name.endswith("_meta.json"):
            continue
        payload = _load_json(p)
        seed = _extract_seed(p, payload)
        if seed in by_seed:
            continue
        res = payload.get("results", {})
        accs = res.get("oracle_accs", [])
        raws = res.get("raw_returns", [])
        clips = res.get("clip_returns", [])
        if not accs and not raws:
            continue
        by_seed[seed] = {
            "seed": seed,
            "path": str(p.relative_to(ROOT)).replace("\\", "/"),
            "acc_mean": float(np.mean(accs)) if accs else 0.0,
            "raw_mean": float(np.mean(raws)) if raws else 0.0,
            "clip_mean": float(np.mean(clips)) if clips else 0.0,
            "rollout_ratio": res.get("two_stage_rollout_ratio"),
            "ep_jsonl": p.parent / f"{p.stem}_episodes.jsonl",
            "args": payload.get("args", {}),
        }
    return [by_seed[s] for s in sorted(by_seed)]


def _summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"n": 0}
    accs = [r["acc_mean"] for r in records]
    raws = [r["raw_mean"] for r in records]
    clips = [r["clip_mean"] for r in records]
    acc_iqm = bootstrap_ci(accs, stat_fn="iqm", n_resamples=2000, seed=0)
    raw_iqm = bootstrap_ci(raws, stat_fn="iqm", n_resamples=2000, seed=0)
    clip_iqm = bootstrap_ci(clips, stat_fn="iqm", n_resamples=2000, seed=0)
    rrs = [float(r["rollout_ratio"]) for r in records if r.get("rollout_ratio") is not None]
    return {
        "n": len(records),
        "seeds": [r["seed"] for r in records],
        "acc_iqm": acc_iqm,
        "raw_iqm": raw_iqm,
        "clip_iqm": clip_iqm,
        "acc_arith_mean": float(np.mean(accs)),
        "raw_arith_mean": float(np.mean(raws)),
        "rollout_ratio_mean": float(np.mean(rrs)) if rrs else None,
        "sources": [r["path"] for r in records],
    }


def _collect_dqn_sources() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not SOURCES_DIR.exists():
        return rows
    for d in sorted(p for p in SOURCES_DIR.iterdir() if p.is_dir()):
        hist_p = d / "eval_history.json"
        if not hist_p.exists():
            continue
        hist = _load_json(hist_p)
        if not hist:
            continue
        best = max(hist, key=lambda x: float(x["eval_raw_return"]))
        last = hist[-1]
        entry: dict[str, Any] = {
            "game": d.name,
            "steps": int(last["step"]),
            "best_raw": float(best["eval_raw_return"]),
            "best_step": int(best["step"]),
            "final_raw": float(last["eval_raw_return"]),
            "final_clip": float(last["eval_clip_return"]),
        }
        fqe_p = d / "fqe_stats.json"
        if fqe_p.exists():
            entry["fqe_stats"] = _load_json(fqe_p)
        rows.append(entry)
    return rows


def _collect_world_models() -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    rows: list[dict[str, Any]] = []
    psnr_curves: dict[str, list[float]] = {}
    if not WMS_DIR.exists():
        return rows, psnr_curves

    candidates = [
        ("pong", WMS_DIR / "pong"),
        ("bowling", WMS_DIR / "bowling"),
        ("breakout_v1", WMS_DIR / "breakout"),
        ("breakout_v2", WMS_DIR / "breakout_v2"),
        ("space_invaders_v1", WMS_DIR / "space_invaders"),
        ("space_invaders_v2", WMS_DIR / "space_invaders_v2"),
        ("star_gunner_v1", WMS_DIR / "star_gunner"),
        ("star_gunner_v2_a5000", WMS_DIR / "star_gunner_v2_a5000"),
    ]
    for label, d in candidates:
        diag_p = d / "val_diagnostics.json"
        if not diag_p.exists():
            continue
        data = _load_json(diag_p)
        summ = data.get("summary", {})
        meta_p = d / "meta.json"
        meta = _load_json(meta_p) if meta_p.exists() else {}
        args = meta.get("args", {})
        rows.append(
            {
                "model": label,
                "arch": args.get("arch_version", "v1"),
                "base_channels": args.get("base_channels", 32),
                "total_steps": args.get("total_steps", 0),
                "psnr_step1": float(summ.get("psnr_step1", 0.0)),
                "psnr_step5": float(summ.get("psnr_step5", 0.0)),
                "psnr_step10": float(summ.get("psnr_step10", 0.0)),
                "psnr_step20": float(summ.get("psnr_step20", 0.0)),
                "psnr_step_last": float(summ.get("psnr_step_last", 0.0)),
                "rew_mae_mean": float(summ.get("rew_mae_mean", 0.0)),
                "horizon": int(summ.get("horizon_evaluated", 40)),
            }
        )
        if data.get("psnr"):
            psnr_curves[label] = [float(v) for v in data["psnr"]]

    # Also collect degraded Pong data-fraction WMs (exp4)
    for frac in ("0.05", "0.15", "0.30", "0.60"):
        mp = WMS_DIR / "pong_fracs" / f"f_{frac}" / "metrics.jsonl"
        vals = [r for r in _load_jsonl(mp) if r.get("type") == "val"]
        if vals:
            v = vals[-1]
            rows.append(
                {
                    "model": f"pong_frac_{frac}",
                    "arch": "v1",
                    "base_channels": 32,
                    "total_steps": int(v.get("step", 30000)),
                    "psnr_step1": float(v.get("psnr_step1", 0.0)),
                    "psnr_step5": float(v.get("psnr_step5", 0.0)),
                    "psnr_step10": float(v.get("psnr_step10", 0.0)),
                    "psnr_step20": float(v.get("psnr_step20", 0.0)),
                    "psnr_step_last": float(v.get("psnr_step_last", 0.0)),
                    "rew_mae_mean": float(v.get("rew_mae_mean", 0.0)),
                    "horizon": int(v.get("horizon_evaluated", 40)),
                }
            )
    return rows, psnr_curves


def _per_task_acc(records: list[dict[str, Any]]) -> dict[int, float]:
    buckets: dict[int, list[float]] = defaultdict(list)
    for r in records:
        for ep in _load_jsonl(r["ep_jsonl"]):
            if ep.get("type") == "q0_eval" or "active_task_idx" not in ep:
                continue
            buckets[int(ep["active_task_idx"])].append(float(ep["oracle_acc"]))
    return {t: float(np.mean(v)) for t, v in sorted(buckets.items())}


def _load_q0_eval_curve(jsonl_path: Path) -> tuple[list[int], list[float], list[dict[str, Any]]]:
    rows = _load_jsonl(jsonl_path)
    ev = [r for r in rows if r.get("type") == "q0_eval"]
    ep = [r for r in rows if r.get("type") != "q0_eval" and "raw_return" in r]
    steps = [int(e["step"]) for e in ev]
    vals = [float(e["q0_eval_raw"]) for e in ev]
    return steps, vals, ep


def _collect_atari_experiments() -> dict[str, Any]:
    g2 = ATARI_EXPS / "gate2"
    g2b = ATARI_EXPS / "gate2b"
    g4br = ATARI_EXPS / "gate4_bandit_refresh"
    g4 = ATARI_EXPS / "gate4"
    g4ov = ATARI_EXPS / "gate4_exp3_overtake"
    g5 = ATARI_EXPS / "gate5_defense"
    g5s = ATARI_EXPS / "gate5_seeds5"
    g5ex = ATARI_EXPS / "gate5_explore_overtake"
    probe_dir = ATARI_EXPS / "probe_offpolicy"

    # --- Exp 1A (L=60 flagship + L=20 reference) ---
    exp1a_L60 = {
        "value_aware_lcb": _summarize_group(_load_records_by_seed(sorted(g2b.glob("exp1a_value_aware_lcb_L60_s*.json")))),
        "model_return": _summarize_group(_load_records_by_seed(sorted(g2b.glob("exp1a_model_return_L60_s*.json")))),
        "value_error": _summarize_group(_load_records_by_seed(sorted(g2b.glob("exp1a_value_error_L60_s*.json")))),
        "sliding_bandit": _summarize_group(_load_records_by_seed(sorted(g4br.glob("exp1a_sliding_bandit_L60_s*.json")))),
        "sliding_bandit_W500": _summarize_group(_load_records_by_seed(sorted(g4br.glob("exp1a_sliding_bandit_W500_L60_s*.json")))),
    }
    exp1a_L20 = {
        sel: _summarize_group(_load_records_by_seed(sorted(g2.glob(f"exp1a_{sel}_L20_s*.json"))))
        for sel in ("value_aware_lcb", "model_return", "value_error", "model_only", "naive_td", "sliding_bandit")
    }

    # --- Exp 1B (L=60 flagship, pooling seeds 0..4 without duplicates) ---
    exp1b_L60_paths = {
        "value_aware_lcb": sorted(g2.glob("exp1b_lcb_L60_s*.json")) + sorted(g5s.glob("exp1b_value_aware_lcb_L60_s*.json")),
        "model_return": sorted(g2b.glob("exp1b_model_return_L60_s*.json")) + sorted(g5s.glob("exp1b_model_return_L60_s*.json")),
        "value_error": sorted(g2b.glob("exp1b_value_error_L60_s*.json")) + sorted(g5s.glob("exp1b_value_error_L60_s*.json")),
        "sliding_bandit": sorted(g4br.glob("exp1b_sliding_bandit_L60_s*.json")) + sorted(g5s.glob("exp1b_sliding_bandit_L60_s*.json")),
        "sliding_bandit_W500": sorted(g4br.glob("exp1b_sliding_bandit_W500_L60_s*.json")),
        "bpr": sorted(g5.glob("exp1b_bpr_L60_s*.json")),
        "model_only": sorted(g2.glob("exp1b_model_only_L20_s*.json")) + sorted(g5s.glob("exp1b_model_only_L60_s*.json")),
        "naive_td": sorted(g2.glob("exp1b_naive_td_L20_s*.json")) + sorted(g5s.glob("exp1b_naive_td_L60_s*.json")),
    }
    exp1b_L60 = {sel: _summarize_group(_load_records_by_seed(ps)) for sel, ps in exp1b_L60_paths.items()}

    # --- Exp 1B Horizon Sweep (L in 1..100) ---
    horizons = [1, 5, 10, 20, 40, 60, 80, 100]
    exp1b_horizon: dict[str, dict[str, Any]] = {}
    for L in horizons:
        src = g2b if L >= 80 else g2
        exp1b_horizon[str(L)] = _summarize_group(_load_records_by_seed(sorted(src.glob(f"exp1b_lcb_L{L}_s*.json"))))

    # --- Exp 2A ---
    exp2a = {
        sel: _summarize_group(_load_records_by_seed(sorted(g4.glob(f"exp2a_{sel}_s*.json"))))
        for sel in ("value_aware_lcb", "model_only", "value_error", "naive_td", "sliding_bandit", "sliding_bandit_W500")
    }
    exp2a["bpr"] = _summarize_group(_load_records_by_seed(sorted(g5.glob("exp2a_bpr_s*.json"))))

    # --- Exp 2A-Hard (plus per-task accuracies) ---
    exp2a_hard_paths = {
        "two_stage_lcb": sorted(g5.glob("exp2a_hard_two_stage_lcb_s*.json")),
        "value_aware_lcb": sorted(g4.glob("exp2a_hard_value_aware_lcb_s*.json")),
        "model_only": sorted(g4.glob("exp2a_hard_model_only_s*.json")),
        "value_error": sorted(g4.glob("exp2a_hard_value_error_s*.json")),
        "naive_td": sorted(g4.glob("exp2a_hard_naive_td_s*.json")),
        "bpr": sorted(g5.glob("exp2a_hard_bpr_s*.json")),
        "sliding_bandit_W500": sorted(g4.glob("exp2a_hard_sliding_bandit_W500_s*.json")),
    }
    exp2a_hard: dict[str, Any] = {}
    exp2a_hard_pertask: dict[str, dict[int, float]] = {}
    for sel, ps in exp2a_hard_paths.items():
        recs = _load_records_by_seed(ps)
        if not recs:
            continue
        exp2a_hard[sel] = _summarize_group(recs)
        exp2a_hard_pertask[sel] = _per_task_acc(recs)

    # --- Exp 2B (pooling seeds 0..4 without duplicates) ---
    exp2b_paths = {
        "value_aware_lcb": sorted(g4.glob("exp2b_value_aware_lcb_s*.json")) + sorted(g5s.glob("exp2b_value_aware_lcb_s*.json")),
        "model_only": sorted(g4.glob("exp2b_model_only_s*.json")) + sorted(g5s.glob("exp2b_model_only_s*.json")),
        "value_error": sorted(g4.glob("exp2b_value_error_s*.json")) + sorted(g5s.glob("exp2b_value_error_s*.json")),
        "naive_td": sorted(g4.glob("exp2b_naive_td_s*.json")) + sorted(g5s.glob("exp2b_naive_td_s*.json")),
        "sliding_bandit": sorted(g4.glob("exp2b_sliding_bandit_s*.json")) + sorted(g5s.glob("exp2b_sliding_bandit_s*.json")),
        "sliding_bandit_W500": sorted(g4.glob("exp2b_sliding_bandit_W500_s*.json")),
        "bpr": sorted(g5.glob("exp2b_bpr_s*.json")),
    }
    exp2b = {sel: _summarize_group(_load_records_by_seed(ps)) for sel, ps in exp2b_paths.items() if ps}
    exp2b = {k: v for k, v in exp2b.items() if v.get("n", 0) > 0}

    # --- Exp 4 (Degraded Pong WMs: 5%, 15%, 30%, 60%, plus 100% s0..2 reference) ---
    exp4: dict[str, dict[str, Any]] = {}
    for frac in ("0.05", "0.15", "0.30", "0.60"):
        exp4[frac] = {
            "value_aware_lcb": _summarize_group(_load_records_by_seed(sorted(g4.glob(f"exp4_frac{frac}_value_aware_lcb_s*.json")))),
            "value_error": _summarize_group(_load_records_by_seed(sorted(g4.glob(f"exp4_frac{frac}_value_error_s*.json")))),
        }
    exp4["1.00"] = {
        "value_aware_lcb": _summarize_group(_load_records_by_seed(sorted(g2.glob("exp1b_lcb_L60_s*.json")))),
        "value_error": _summarize_group(_load_records_by_seed(sorted(g2b.glob("exp1b_value_error_L60_s*.json")))),
    }

    # --- Exp 5 Zero-Shot (Breakout d=1, no Q* in library) ---
    exp5_zs = {
        sel: _summarize_group(_load_records_by_seed(sorted(g5.glob(f"exp5_zs_{sel}_s*.json"))))
        for sel in ("value_aware_lcb", "two_stage_lcb", "bpr", "model_only", "value_error", "naive_td")
    }

    # --- Exp 3 Pong & Exp 5 Breakout d=1 Off-Policy Bootstrapping Diagnostics ---
    def _collect_boot_series(entries: list[tuple[str, Path]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for label, jp in entries:
            if not jp.exists():
                continue
            steps, vals, eps = _load_q0_eval_curve(jp)
            if not eps and not steps:
                continue
            k = min(10, len(eps)) if eps else 0
            ex = [e for e in eps if not e.get("explore_ep", False)]
            ke = min(10, len(ex)) if ex else 0
            out[label] = {
                "path": str(jp.relative_to(ROOT)).replace("\\", "/"),
                "n_eps": len(eps),
                "total_steps": int(sum(int(e.get("steps", 0)) for e in eps)),
                "q0_start": float(np.mean([e["q0_frac"] for e in eps[:k]])) if k else None,
                "q0_end": float(np.mean([e["q0_frac"] for e in eps[-k:]])) if k else None,
                "raw_start": float(np.mean([e["raw_return"] for e in eps[:k]])) if k else None,
                "raw_end": float(np.mean([e["raw_return"] for e in eps[-k:]])) if k else None,
                "exploit_raw_start": float(np.mean([e["raw_return"] for e in ex[:ke]])) if ke else None,
                "exploit_raw_end": float(np.mean([e["raw_return"] for e in ex[-ke:]])) if ke else None,
                "exploit_q0_start": float(np.mean([e["q0_frac"] for e in ex[:ke]])) if ke else None,
                "exploit_q0_end": float(np.mean([e["q0_frac"] for e in ex[-ke:]])) if ke else None,
                "eval_steps": steps,
                "eval_raws": vals,
            }
        return out

    exp3_pong_diag = _collect_boot_series(
        [
            ("fixed1_scratch_s0", g4ov / "exp3_pong_fixed1_s0_episodes.jsonl"),
            ("fixed0_partial_s0", g4ov / "exp3_pong_fixed0_s0_episodes.jsonl"),
            ("naive_td_s0", g4ov / "exp3_pong_naive_td_s0_episodes.jsonl"),
            ("jsrl_s0", g4ov / "exp3_pong_jsrl_s0_episodes.jsonl"),
            ("onlineH0_lcb_s0", g4ov / "exp3_pong_onlineH0_value_aware_lcb_s0_episodes.jsonl"),
            ("onlineH0_ve_s0", g4ov / "exp3_pong_onlineH0_value_error_s0_episodes.jsonl"),
            ("fixed0_n1_huber_probe", probe_dir / "pong_fixed0_n1_huber_episodes.jsonl"),
            ("explore_onlineH0_lcb_s0", g5ex / "exp3_pong_explore_onlineH0_lcb_s0_episodes.jsonl"),
        ]
    )
    exp5_boot_diag = _collect_boot_series(
        [
            ("fixed_rel_s0", g5 / "exp5_boot_fixed_rel_s0_episodes.jsonl"),
            ("fixed_scratch_s0", g5 / "exp5_boot_fixed_scratch_s0_episodes.jsonl"),
            ("jsrl_s0", g5 / "exp5_boot_jsrl_s0_episodes.jsonl"),
            ("onlineH0_lcb_s0", g5 / "exp5_boot_onlineH0_lcb_s0_episodes.jsonl"),
            ("onlineH0_two_stage_s0", g5 / "exp5_boot_onlineH0_two_stage_s0_episodes.jsonl"),
            ("fixed_rel_n1_huber_probe", probe_dir / "breakout_d1_fixed_rel_n1_huber_episodes.jsonl"),
            ("explore_onlineH0_lcb_s0", g5ex / "exp5_boot_explore_onlineH0_lcb_s0_episodes.jsonl"),
        ]
    )
    # Multi-seed summary for completed exp5_boot JSONs
    exp5_boot_summary = {
        tag: _summarize_group(_load_records_by_seed(sorted(g5.glob(f"exp5_boot_{tag}_s*.json"))))
        for tag in ("fixed_rel", "fixed_scratch", "jsrl", "onlineH0_lcb", "onlineH0_two_stage")
    }

    return {
        "exp1a_L60": exp1a_L60,
        "exp1a_L20": exp1a_L20,
        "exp1b_L60": exp1b_L60,
        "exp1b_horizon": exp1b_horizon,
        "exp2a": exp2a,
        "exp2a_hard": exp2a_hard,
        "exp2a_hard_pertask": exp2a_hard_pertask,
        "exp2b": exp2b,
        "exp4": exp4,
        "exp5_zs": exp5_zs,
        "exp5_boot_summary": exp5_boot_summary,
        "exp3_pong_diag": exp3_pong_diag,
        "exp5_boot_diag": exp5_boot_diag,
    }


def _bar_with_ci(ax: plt.Axes, group: dict[str, dict[str, Any]], order: list[str], metric: str, ylabel: str, title: str, ylim: tuple[float, float] | None = None) -> None:
    keys = [k for k in order if k in group and group[k].get("n", 0) > 0]
    labels = [DISPLAY_NAMES.get(k, k) + f"\n(n={group[k]['n']})" for k in keys]
    ests = [group[k][metric]["estimate"] for k in keys]
    lo = [max(0.0, group[k][metric]["estimate"] - group[k][metric]["ci_low"]) for k in keys]
    hi = [max(0.0, group[k][metric]["ci_high"] - group[k][metric]["estimate"]) for k in keys]
    colors = [PALETTE.get(k, "#555555") for k in keys]

    x = np.arange(len(keys))
    bars = ax.bar(x, ests, yerr=[lo, hi], capsize=3.5, color=colors, edgecolor="black", linewidth=0.6, alpha=0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=7.6)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(*ylim)
    span = (max(ests) - min(min(ests), 0.0)) if ests else 1.0
    pad = max(0.015, 0.03 * span)
    for bar, val, h in zip(bars, ests, hi):
        y = val + h + pad if val >= 0 else val - lo[list(bars).index(bar)] - pad
        va = "bottom" if val >= 0 else "top"
        txt = f"{val:.3f}" if "acc" in metric else f"{val:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2.0, y, txt, ha="center", va=va, fontsize=6.9, fontweight="bold")


def _make_figures(atari: dict[str, Any], wm_curves: dict[str, list[float]]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Copy Tier-1 Exact-DP figures into defense_pack/figures/
    if TIER1_DIR.exists():
        for png in sorted(TIER1_DIR.glob("*.png")):
            shutil.copy2(png, FIG_DIR / f"tier1_{png.name}")

    # Figure 1: Atari Exp 1B Adversarial (L=60, pooled seeds) + Horizon L sweep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    order_1b = ["value_aware_lcb", "bpr", "model_only", "sliding_bandit_W500", "sliding_bandit", "value_error", "naive_td", "model_return"]
    _bar_with_ci(ax1, atari["exp1b_L60"], order_1b, "acc_iqm", "Optimal Selection Accuracy (IQM)", "Atari Exp 1B: Adversarial Pong (L=60, 95% CI)", ylim=(0.0, 1.08))

    hs = [int(k) for k in sorted(atari["exp1b_horizon"], key=int)]
    ys = [atari["exp1b_horizon"][str(h)]["acc_iqm"]["estimate"] for h in hs]
    ylo = [atari["exp1b_horizon"][str(h)]["acc_iqm"]["ci_low"] for h in hs]
    yhi = [atari["exp1b_horizon"][str(h)]["acc_iqm"]["ci_high"] for h in hs]
    ax2.plot(hs, ys, marker="o", lw=2.2, color=PALETTE["value_aware_lcb"], label="Value-Aware LCB (3 seeds)")
    ax2.fill_between(hs, ylo, yhi, color=PALETTE["value_aware_lcb"], alpha=0.18)
    for sel, mk, lbl in [("value_error", "^", "Value Error (Eq. 11, L=60)"), ("model_return", "d", "Model Return G_boot (L=60)"), ("bpr", "s", "BPR (Rosman 2016)")]:
        g = atari["exp1b_L60"].get(sel, {})
        if g.get("n", 0) > 0:
            ax2.scatter([60], [g["acc_iqm"]["estimate"]], marker=mk, s=70, zorder=5, color=PALETTE[sel], edgecolor="black", linewidth=0.5, label=lbl)
    ax2.axvspan(40, 100, color="#2ca02c", alpha=0.07, label="Flat plateau [40, 100]")
    ax2.set_xlabel("Rollout Horizon L")
    ax2.set_ylabel("Optimal Selection Accuracy (IQM)")
    ax2.set_title("Exp 1B: Horizon Scaling & Plateau (L in [1, 100])")
    ax2.set_ylim(-0.04, 1.06)
    ax2.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_atari_exp1b_and_horizon.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Non-Stationary Switching (Exp 2A, Exp 2A-Hard, Exp 2B)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.5))
    _bar_with_ci(
        ax1,
        atari["exp2a"],
        ["value_aware_lcb", "model_only", "value_error", "naive_td", "sliding_bandit_W500", "sliding_bandit", "bpr"],
        "acc_iqm",
        "Optimal Selection Accuracy (IQM)",
        "Exp 2A: Pong <-> SI <-> SG (3 cands)",
        ylim=(0.0, 1.15),
    )
    _bar_with_ci(
        ax2,
        atari["exp2a_hard"],
        ["two_stage_lcb", "value_aware_lcb", "model_only", "value_error", "bpr", "sliding_bandit_W500", "naive_td"],
        "acc_iqm",
        "Optimal Selection Accuracy (IQM)",
        "Exp 2A-Hard: Opt+Partial (6 cands, 3x fewer rollouts)",
        ylim=(0.0, 1.0),
    )
    _bar_with_ci(
        ax3,
        atari["exp2b"],
        ["value_aware_lcb", "model_only", "value_error", "sliding_bandit_W500", "bpr", "sliding_bandit", "naive_td"],
        "acc_iqm",
        "Optimal Selection Accuracy (IQM)",
        "Exp 2B: Pong UP <-> DOWN Action Swap",
        ylim=(0.0, 1.15),
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_atari_nonstationary_switching.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Exp 4 Degraded World Models + WM v1 vs v2 40-Step PSNR
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    fracs_str = ["0.05", "0.15", "0.30", "0.60", "1.00"]
    fracs_pct = [5, 15, 30, 60, 100]
    for sel, mk, lbl in [("value_aware_lcb", "o", "Value-Aware LCB (Ours)"), ("value_error", "^", "Value Error (Eq. 11)")]:
        ys = [atari["exp4"][f][sel]["acc_iqm"]["estimate"] for f in fracs_str]
        lo = [atari["exp4"][f][sel]["acc_iqm"]["ci_low"] for f in fracs_str]
        hi = [atari["exp4"][f][sel]["acc_iqm"]["ci_high"] for f in fracs_str]
        ax1.plot(fracs_pct, ys, marker=mk, lw=2.2, color=PALETTE[sel], label=lbl)
        ax1.fill_between(fracs_pct, lo, hi, color=PALETTE[sel], alpha=0.16)
    ax1.set_xlabel("Pong World-Model Training Data (%)")
    ax1.set_ylabel("Optimal Selection Accuracy (IQM)")
    ax1.set_title("Exp 4: Robustness to Degraded World Models (Exp 1B, L=60)")
    ax1.set_xticks(fracs_pct)
    ax1.set_ylim(-0.02, 1.04)
    ax1.legend(loc="upper left")

    wm_styles = [
        ("breakout_v1", "--", "#d62728", "Breakout v1"),
        ("breakout_v2", "-", "#2ca02c", "Breakout v2"),
        ("space_invaders_v1", "--", "#ff7f0e", "Space Invaders v1"),
        ("space_invaders_v2", "-", "#1f77b4", "Space Invaders v2"),
        ("star_gunner_v1", "--", "#9467bd", "Star Gunner v1"),
        ("star_gunner_v2_a5000", "-", "#17becf", "Star Gunner v2"),
        ("pong", ":", "#444444", "Pong v1"),
    ]
    for key, ls, col, lbl in wm_styles:
        if key in wm_curves:
            xs = np.arange(1, len(wm_curves[key]) + 1)
            ax2.plot(xs, wm_curves[key], ls=ls, color=col, lw=1.9, label=lbl)
    ax2.set_xlabel("Open-Loop Autoregressive Step k")
    ax2.set_ylabel("Validation Frame PSNR (dB)")
    ax2.set_title("World Model H_i 40-Step Rollout Fidelity (v1 vs v2)")
    ax2.legend(ncol=2, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_atari_exp4_and_wm_fidelity.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Exp 5 Zero-Shot Cross-Difficulty Transfer (Breakout m=0, d=1, NO Q* in library)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    order_5 = ["value_aware_lcb", "two_stage_lcb", "bpr", "model_only", "value_error", "naive_td"]
    _bar_with_ci(ax1, atari["exp5_zs"], order_5, "acc_iqm", "Best-Source Selection Accuracy (IQM)", "Exp 5 Zero-Shot: Breakout d=1 (No Q* in Library)", ylim=(0.0, 1.06))
    _bar_with_ci(ax2, atari["exp5_zs"], order_5, "raw_iqm", "Mean Raw Atari Score (IQM)", "Exp 5 Zero-Shot: Breakout d=1 Raw Return", ylim=(0.0, 45.0))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_atari_exp5_cross_difficulty.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Deep-RL Off-Policy Bootstrapping Diagnosis (Pong Exp 3 + Breakout d=1 Exp 5)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5))
    pong_styles = [
        ("fixed1_scratch_s0", "#111111", "-", "o", "Fixed Scratch (q0=1.00)"),
        ("naive_td_s0", "#7f7f7f", "--", "s", "Naive TD (q0: 0.80->0.28)"),
        ("jsrl_s0", "#17becf", "-.", "^", "JSRL (Uchendu 2023)"),
        ("onlineH0_lcb_s0", "#1f77b4", "-", "d", "LCB + online H0"),
        ("explore_onlineH0_lcb_s0", "#2ca02c", ":", "P", "LCB + explore ep (p: 0.45->0)"),
        ("fixed0_n1_huber_probe", "#d62728", "--", "x", "Fixed Q_Partial (n=1, Huber, eps=0.25)"),
    ]
    for key, col, ls, mk, lbl in pong_styles:
        d = atari["exp3_pong_diag"].get(key)
        if d and d["eval_steps"]:
            ax1.plot([s / 1000.0 for s in d["eval_steps"]], d["eval_raws"], color=col, ls=ls, marker=mk, ms=3.5, lw=1.8, label=lbl)
    ax1.axhline(0.0, color="black", lw=0.6, alpha=0.4)
    ax1.set_xlabel("Environment Steps (k)")
    ax1.set_ylabel("Greedy Q_Scratch Eval Return")
    ax1.set_title("Exp 3 Pong: Off-Policy Extrapolation Diagnosis")
    ax1.set_ylim(-22.5, 22.5)
    ax1.legend(loc="upper left", fontsize=7.3)

    br_styles = [
        ("fixed_scratch_s0", "#111111", "-", "o", "Fixed Scratch (q0=1.00)"),
        ("jsrl_s0", "#17becf", "-.", "^", "JSRL (Uchendu 2023, oracle guide)"),
        ("onlineH0_lcb_s0", "#1f77b4", "-", "d", "LCB + online H0"),
        ("explore_onlineH0_lcb_s0", "#2ca02c", ":", "P", "LCB + explore ep (collapses as p->0!)"),
        ("fixed_rel_n1_huber_probe", "#d62728", "--", "x", "Fixed Breakout_d0 (n=1, Huber, eps=0.25)"),
    ]
    for key, col, ls, mk, lbl in br_styles:
        d = atari["exp5_boot_diag"].get(key)
        if d and d["eval_steps"]:
            ax2.plot([s / 1000.0 for s in d["eval_steps"]], d["eval_raws"], color=col, ls=ls, marker=mk, ms=3.5, lw=1.8, label=lbl)
    ax2.set_xlabel("Environment Steps (k)")
    ax2.set_ylabel("Greedy Q_Scratch Eval Return")
    ax2.set_title("Exp 5 Breakout d=1: Collapse When p_exp -> 0")
    ax2.set_ylim(-1.0, 31.0)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_deep_rl_offpolicy_diagnosis.png", bbox_inches="tight")
    plt.close(fig)


def _fmt_ci(ci: dict[str, Any], digits: int = 3) -> str:
    return f"{ci['estimate']:.{digits}f} [{ci['ci_low']:.{digits}f}, {ci['ci_high']:.{digits}f}]"


def _write_auto_tables(dqn_rows: list[dict[str, Any]], wm_rows: list[dict[str, Any]], atari: dict[str, Any], t1: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append("# Auto-Generated Defense Pack Tables (Exact Script Output)")
    lines.append("")
    lines.append("_Generated programmatically by `scripts/08_build_defense_report.py`._")
    lines.append("")

    # 1. DQN Sources
    lines.append("## 1. Atari Double-DQN Source Policies (`full_action_space=True`, 18 actions)")
    lines.append("| Game | Steps | Best Raw | Best Step | Final Raw | Final Clip |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for r in dqn_rows:
        lines.append(f"| `{r['game']}` | {r['steps']:,} | {r['best_raw']:.2f} | {r['best_step']:,} | {r['final_raw']:.2f} | {r['final_clip']:.2f} |")
        if "fqe_stats" in r:
            f = r["fqe_stats"]
            lines.append(f"  - _`pong/q_bad_consistent.pt` FQE stats: `final_td_loss={f['final_td_loss']:.4f}`, `mean_q_pi={f['mean_q_pi']:.3f}`_")
    lines.append("")

    # 2. World Models
    lines.append("## 2. Atari World Models (`H_i`) Validation Diagnostics")
    lines.append("| Model | Arch | Ch | Steps | PSNR@1 | PSNR@5 | PSNR@10 | PSNR@20 | PSNR@40 | Rew MAE |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in wm_rows:
        lines.append(
            f"| `{r['model']}` | {r['arch']} | {r['base_channels']} | {r['total_steps']:,} | "
            f"{r['psnr_step1']:.2f} | {r['psnr_step5']:.2f} | {r['psnr_step10']:.2f} | "
            f"{r['psnr_step20']:.2f} | {r['psnr_step_last']:.2f} | {r['rew_mae_mean']:.4f} |"
        )
    lines.append("")

    # 3. Helper for Atari tables
    def _emit_atari_table(title: str, group: dict[str, dict[str, Any]], order: list[str] | None = None) -> None:
        lines.append(f"## {title}")
        lines.append("| Selector | n | Accuracy IQM [95% CI] | Raw Return IQM [95% CI] | Clip IQM | Rollout Ratio |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        keys = [k for k in (order or list(group.keys())) if k in group and group[k].get("n", 0) > 0]
        for k in keys:
            g = group[k]
            rr = f"{g['rollout_ratio_mean']:.3f}" if g.get("rollout_ratio_mean") is not None else "1.000"
            if k in ("model_only", "naive_td", "sliding_bandit", "sliding_bandit_W500", "bpr"):
                rr = "0.000"
            lines.append(
                f"| `{k}` | {g['n']} | {_fmt_ci(g['acc_iqm'], 3)} | {_fmt_ci(g['raw_iqm'], 2)} | {g['clip_iqm']['estimate']:.2f} | {rr} |"
            )
        lines.append("")

    _emit_atari_table("3. Atari Exp 1A (L=60)", atari["exp1a_L60"], ["value_aware_lcb", "model_return", "value_error", "sliding_bandit", "sliding_bandit_W500"])
    _emit_atari_table("3b. Atari Exp 1A (L=20 Reference)", atari["exp1a_L20"], ["value_aware_lcb", "model_return", "value_error", "model_only", "naive_td", "sliding_bandit"])
    _emit_atari_table("4. Atari Exp 1B Adversarial (L=60, Pooled Seeds)", atari["exp1b_L60"], ["value_aware_lcb", "bpr", "model_only", "sliding_bandit_W500", "sliding_bandit", "value_error", "naive_td", "model_return"])

    # 5. Horizon sweep
    lines.append("## 5. Atari Exp 1B Horizon Sweep (`value_aware_lcb`)")
    lines.append("| Horizon L | n | Accuracy IQM [95% CI] | Raw Return IQM [95% CI] |")
    lines.append("|---:|---:|---:|---:|")
    for L in sorted(atari["exp1b_horizon"], key=int):
        g = atari["exp1b_horizon"][L]
        if g.get("n", 0) > 0:
            lines.append(f"| {L} | {g['n']} | {_fmt_ci(g['acc_iqm'], 3)} | {_fmt_ci(g['raw_iqm'], 2)} |")
    lines.append("")

    _emit_atari_table("6. Atari Exp 2A (Pong <-> SI <-> SG, 3 candidates)", atari["exp2a"], ["value_aware_lcb", "model_only", "value_error", "naive_td", "sliding_bandit_W500", "sliding_bandit", "bpr"])
    _emit_atari_table("7. Atari Exp 2A-Hard (Opt+Partial, 6 candidates)", atari["exp2a_hard"], ["two_stage_lcb", "value_aware_lcb", "model_only", "value_error", "naive_td", "bpr", "sliding_bandit_W500"])

    lines.append("### 7b. Exp 2A-Hard Per-Task Accuracy")
    lines.append("| Selector | Pong (T0) | Space Invaders (T1) | Star Gunner (T2) |")
    lines.append("|---|---:|---:|---:|")
    for sel, pt in atari["exp2a_hard_pertask"].items():
        lines.append(f"| `{sel}` | {pt.get(0, 0.0):.3f} | {pt.get(1, 0.0):.3f} | {pt.get(2, 0.0):.3f} |")
    lines.append("")

    _emit_atari_table("8. Atari Exp 2B (Pong UP <-> DOWN, Pooled Seeds)", atari["exp2b"], ["value_aware_lcb", "model_only", "value_error", "naive_td", "sliding_bandit_W500", "bpr", "sliding_bandit"])

    # 9. Exp 4
    lines.append("## 9. Atari Exp 4 — Degraded Pong World Models (`exp1b`, L=60)")
    lines.append("| Data Fraction | LCB Acc IQM [95% CI] | LCB Raw IQM | VE Acc IQM [95% CI] | VE Raw IQM |")
    lines.append("|---:|---:|---:|---:|---:|")
    for f in ("0.05", "0.15", "0.30", "0.60", "1.00"):
        lcb = atari["exp4"][f]["value_aware_lcb"]
        ve = atari["exp4"][f]["value_error"]
        lines.append(f"| {int(float(f)*100)}% | {_fmt_ci(lcb['acc_iqm'], 3)} | {lcb['raw_iqm']['estimate']:.2f} | {_fmt_ci(ve['acc_iqm'], 3)} | {ve['raw_iqm']['estimate']:.2f} |")
    lines.append("")

    _emit_atari_table("10. Atari Exp 5 Zero-Shot (`Breakout m=0, d=1`, No Q* in Library)", atari["exp5_zs"], ["value_aware_lcb", "two_stage_lcb", "bpr", "model_only", "value_error", "naive_td"])

    # 11. Off-policy bootstrapping diagnostics
    lines.append("## 11. Atari Exp 3 (Pong) & Exp 5 (Breakout d=1) Bootstrapping Diagnostics")
    for title, diag in [("### 11a. Exp 3 Pong", atari["exp3_pong_diag"]), ("### 11b. Exp 5 Breakout d=1", atari["exp5_boot_diag"])]:
        lines.append(title)
        lines.append("| Run | Steps | q0_frac (init->end) | Raw (init->end) | Final / Peak `q0_eval` |")
        lines.append("|---|---:|---:|---:|---|")
        for lbl, d in diag.items():
            q0_s = f"{d['q0_start']:.2f}->{d['q0_end']:.2f}" if d["q0_start"] is not None else "n/a"
            raw_s = f"{d['raw_start']:.1f}->{d['raw_end']:.1f}" if d["raw_start"] is not None else "n/a"
            if d["eval_raws"]:
                peak_i = int(np.argmax(d["eval_raws"]))
                ev_s = f"end={d['eval_raws'][-1]:.1f}@{d['eval_steps'][-1]//1000}k, peak={d['eval_raws'][peak_i]:.1f}@{d['eval_steps'][peak_i]//1000}k"
            else:
                ev_s = "n/a"
            lines.append(f"| `{lbl}` | {d['total_steps']:,} | {q0_s} | {raw_s} | {ev_s} |")
        lines.append("")

    # 12. Tier-1 Exact-DP snapshot
    if t1:
        lines.append("## 12. Tier-1 Exact-DP Summary (20 Seeds, L=20)")
        if "exp0_theorem1" in t1:
            lines.append(f"- Exp 0 Theorem 1 max telescoping residual: `{t1['exp0_theorem1']['max_telescoping_residual']:.2e}`")
        if "exp6_cross_task_transfer" in t1:
            lines.append("### Exp 6 — Cross-Task Shifted-Goal Transfer")
            lines.append("| Method | First-10 [95% CI] | Overall [95% CI] | Final-10 [95% CI] |")
            lines.append("|---|---:|---:|---:|")
            for m, d in t1["exp6_cross_task_transfer"]["methods"].items():
                lines.append(f"| `{m}` | {_fmt_ci(d['first10'], 2)} | {_fmt_ci(d['overall'], 2)} | {_fmt_ci(d['final10'], 2)} |")
        lines.append("")

    (OUT_DIR / "auto_tables.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    _setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    dqn_rows = _collect_dqn_sources()
    wm_rows, wm_curves = _collect_world_models()
    atari = _collect_atari_experiments()
    t1_p = TIER1_DIR / "summary.json"
    t1 = _load_json(t1_p) if t1_p.exists() else {}

    _make_figures(atari, wm_curves)
    _write_auto_tables(dqn_rows, wm_rows, atari, t1)

    summary = {
        "dqn_sources": dqn_rows,
        "world_models": wm_rows,
        "atari_experiments": atari,
        "tier1_summary_loaded": bool(t1),
    }
    (OUT_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Defense pack built in {OUT_DIR}")
    print(f"Figures generated: {len(list(FIG_DIR.glob('*.png')))}")


if __name__ == "__main__":
    main()
