"""Automated analyzer & feedback-pack builder for DQN, World Model, and Atari transfer runs."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from n_to_1.evaluation.logger import load_jsonl
from n_to_1.evaluation.metrics import bootstrap_ci


def _analyze_dqn_runs(runs_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Discover DQN runs via eval_history.json or metrics.jsonl (containing type=='eval')."""
    dqn_dirs: set[Path] = set()
    for p in runs_dir.rglob("eval_history.json"):
        dqn_dirs.add(p.parent)
    for p in runs_dir.rglob("metrics.jsonl"):
        if (p.parent / "q_best.pt").exists() or (p.parent / "q_final.pt").exists():
            dqn_dirs.add(p.parent)

    summaries: list[dict[str, Any]] = []
    curves: dict[str, tuple[list[int], list[float]]] = {}

    for d in sorted(dqn_dirs):
        label = str(d.relative_to(runs_dir))
        eval_hist_path = d / "eval_history.json"
        if eval_hist_path.exists():
            records = json.loads(eval_hist_path.read_text(encoding="utf-8"))
        else:
            records = [r for r in load_jsonl(d / "metrics.jsonl") if r.get("type") == "eval"]

        if not records:
            # Fallback to training episodes if no eval yet
            eps = [r for r in load_jsonl(d / "metrics.jsonl") if r.get("type") == "episode"]
            if not eps:
                continue
            steps = [int(r["step"]) for r in eps]
            raws = [float(r["ep_raw"]) for r in eps]
            summaries.append(
                {
                    "run": label,
                    "status": "in_progress_train_only",
                    "last_step": steps[-1],
                    "best_raw": float(max(raws)),
                    "final_raw": float(np.mean(raws[-min(10, len(raws)) :])),
                    "final_clip": float(np.mean([float(r["ep_clip"]) for r in eps[-min(10, len(eps)) :]])),
                }
            )
            curves[label] = (steps, raws)
            continue

        steps = [int(r["step"]) for r in records]
        raws = [float(r["eval_raw_return"]) for r in records]
        clips = [float(r["eval_clip_return"]) for r in records]
        summaries.append(
            {
                "run": label,
                "status": "complete" if eval_hist_path.exists() else "in_progress",
                "last_step": steps[-1],
                "best_raw": float(max(raws)),
                "final_raw": raws[-1],
                "final_clip": clips[-1],
            }
        )
        curves[label] = (steps, raws)

    if curves:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for label, (steps, raws) in curves.items():
            ax.plot(steps, raws, marker="o", ms=3, lw=1.7, label=label)
        ax.set_xlabel("Training Steps")
        ax.set_ylabel("Mean Raw Atari Return")
        ax.set_title("Atari Double-DQN Learning Curves")
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "dqn_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return summaries


def _analyze_world_models(runs_dir: Path, out_dir: Path) -> list[dict[str, Any]]:
    """Discover World Model runs via val_diagnostics.json or metrics.jsonl."""
    wm_dirs: set[Path] = set()
    for p in runs_dir.rglob("val_diagnostics.json"):
        wm_dirs.add(p.parent)
    for p in runs_dir.rglob("metrics.jsonl"):
        if (p.parent / "world_model.pt").exists() or any(
            r.get("type") == "val" for r in load_jsonl(p)[:5]
        ):
            wm_dirs.add(p.parent)

    gif_out = out_dir / "gifs"
    gif_out.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, Any]] = []
    psnr_curves: dict[str, list[float]] = {}

    for d in sorted(wm_dirs):
        label = str(d.relative_to(runs_dir))
        diag_p = d / "val_diagnostics.json"
        if diag_p.exists():
            data = json.loads(diag_p.read_text(encoding="utf-8"))
            summ = data.get("summary", {})
            psnrs = data.get("psnr", [])
            summaries.append({"run": label, **summ})
            if psnrs:
                psnr_curves[label] = psnrs
        else:
            vals = [r for r in load_jsonl(d / "metrics.jsonl") if r.get("type") == "val"]
            if vals:
                last = vals[-1]
                summaries.append(
                    {
                        "run": label,
                        "psnr_step1": last.get("psnr_step1", 0.0),
                        "psnr_step5": last.get("psnr_step5", 0.0),
                        "psnr_step10": last.get("psnr_step10", 0.0),
                        "psnr_step20": last.get("psnr_step20", 0.0),
                        "psnr_step_last": last.get("psnr_step_last", 0.0),
                        "rew_mae_mean": last.get("rew_mae_mean", 0.0),
                        "horizon_evaluated": last.get("horizon_evaluated", 0),
                    }
                )

        for gif in sorted(d.glob("rollout_diag*.gif")):
            safe_name = f"{label.replace('/', '_').replace('\\', '_')}_{gif.name}"
            shutil.copy2(gif, gif_out / safe_name)

    if psnr_curves:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for label, psnrs in psnr_curves.items():
            ax.plot(np.arange(1, len(psnrs) + 1), psnrs, marker="o", ms=2.5, lw=1.7, label=label)
        ax.set_xlabel("Open-Loop Rollout Step $k$")
        ax.set_ylabel("Validation Frame PSNR (dB)")
        ax.set_title("World Model $H_i$ Multi-Step Rollout Fidelity")
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "wm_psnr_curves.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return summaries


def _analyze_experiments(runs_dir: Path, out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate Atari experiment JSON + streaming episode JSONL logs."""
    grouped: dict[tuple[str, str, int, bool], list[dict[str, Any]]] = defaultdict(list)

    # Helper to keep exp4 fractions, exp3 envs/onlineH0, SW-UCB windows, and fixed arms distinct
    def _atari_group_key(args: dict[str, Any], stem: str) -> tuple[str, str, int, bool]:
        exp = str(args.get("experiment", "unknown"))
        sel = str(args.get("selector", "unknown"))
        if stem.startswith("exp4_frac"):
            parts = stem.split("_")
            if len(parts) >= 2:
                exp = f"{parts[0]}_{parts[1]}"
        elif exp == "exp3":
            env_raw = str(args.get("target_env", "PongNoFrameskip-v4")).replace("NoFrameskip-v4", "").lower()
            if args.get("online_h0", False):
                decay_steps = int(args.get("exp3_eps_decay_steps", 100000))
                if decay_steps > 100000:
                    exp = f"exp3_{env_raw}_onlineH0_eps{decay_steps // 1000}k"
                else:
                    exp = f"exp3_{env_raw}_onlineH0"
            else:
                exp = f"exp3_{env_raw}"
            if float(args.get("q0_explore_ep_start", 0.0)) > 0.0 or float(args.get("q0_explore_ep_end", 0.0)) > 0.0:
                exp = f"{exp}_explore"
        elif exp == "exp5":
            env_raw = str(args.get("target_env", "PongNoFrameskip-v4")).replace("NoFrameskip-v4", "").lower()
            m_tag = args.get("env_mode")
            d_tag = args.get("env_difficulty")
            md = f"_m{0 if m_tag is None else m_tag}_d{0 if d_tag is None else d_tag}"
            scr = "_scratch" if args.get("exp5_with_scratch", False) else ""
            exp = f"exp5_{env_raw}{md}{scr}"
            if float(args.get("q0_explore_ep_start", 0.0)) > 0.0 or float(args.get("q0_explore_ep_end", 0.0)) > 0.0:
                exp = f"{exp}_explore"

        if sel.lower() == "sliding_bandit":
            bw = int(args.get("bandit_window", 50))
            if bw != 50:
                sel = f"sliding_bandit_W{bw}"
        elif sel.lower() == "fixed":
            sel = f"fixed_{int(args.get('fixed_index', 0))}"

        return (
            exp,
            sel,
            int(args.get("horizon_L", 20)),
            bool(args.get("decoupled", False)),
        )

    # First index completed JSON files
    seen_stems: set[Path] = set()
    for p in sorted(runs_dir.rglob("*.json")):
        if p.name in ("eval_history.json", "train_log.json", "val_diagnostics.json", "fqe_stats.json", "summary.json", "summary_report.json") or p.name.endswith("_meta.json") or p.name == "meta.json":
            continue
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "args" not in payload or "results" not in payload:
            continue
        args = payload["args"]
        res = payload["results"]
        ep_jsonl = p.parent / f"{p.stem}_episodes.jsonl"
        ep_records = [r for r in load_jsonl(ep_jsonl) if "raw_return" in r]
        seen_stems.add(p.parent / p.stem)

        key = _atari_group_key(args, p.stem)
        grouped[key].append(
            {
                "path": str(p.relative_to(runs_dir)),
                "raw_mean": float(np.mean(res["raw_returns"])) if res.get("raw_returns") else 0.0,
                "clip_mean": float(np.mean(res["clip_returns"])) if res.get("clip_returns") else 0.0,
                "acc_mean": float(np.mean(res["oracle_accs"])) if res.get("oracle_accs") else 0.0,
                "ep_records": ep_records,
            }
        )

    # Also pick up in-progress *_episodes.jsonl runs whose final json isn't written yet
    for ep_p in sorted(runs_dir.rglob("*_episodes.jsonl")):
        stem = ep_p.name[: -len("_episodes.jsonl")]
        if (ep_p.parent / stem) in seen_stems:
            continue
        meta_p = ep_p.parent / f"{stem}_meta.json"
        if not meta_p.exists():
            continue
        args = json.loads(meta_p.read_text(encoding="utf-8")).get("args", {})
        ep_records = [r for r in load_jsonl(ep_p) if "raw_return" in r]
        if not ep_records:
            continue
        key = _atari_group_key(args, stem)
        grouped[key].append(
            {
                "path": str(ep_p.relative_to(runs_dir)),
                "raw_mean": float(np.mean([r["raw_return"] for r in ep_records])),
                "clip_mean": float(np.mean([r["clip_return"] for r in ep_records])),
                "acc_mean": float(np.mean([r["oracle_acc"] for r in ep_records])),
                "ep_records": ep_records,
            }
        )

    rows: list[dict[str, Any]] = []
    cand_diag_tables: dict[str, dict[str, dict[str, float]]] = {}

    for (exp, sel, L, decoupled), runs in sorted(grouped.items()):
        raw_s = bootstrap_ci([r["raw_mean"] for r in runs], stat_fn="iqm")
        clip_s = bootstrap_ci([r["clip_mean"] for r in runs], stat_fn="iqm")
        acc_s = bootstrap_ci([r["acc_mean"] for r in runs], stat_fn="iqm")

        # Aggregate per-candidate diagnostic means across all episodes & seeds
        agg_cand: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for r in runs:
            for ep in r["ep_records"]:
                for cname, metrics in ep.get("candidate_means", {}).items():
                    for mk, mv in metrics.items():
                        agg_cand[cname][mk].append(float(mv))

        cand_table = {
            cname: {mk: float(np.mean(vals)) for mk, vals in mdict.items()}
            for cname, mdict in agg_cand.items()
        }
        group_id = f"{exp}|{sel}|L={L}|decoupled={decoupled}"
        if cand_table:
            cand_diag_tables[group_id] = cand_table

        rows.append(
            {
                "experiment": exp,
                "selector": sel,
                "horizon_L": L,
                "decoupled": decoupled,
                "n_runs": len(runs),
                "raw_iqm": raw_s["estimate"],
                "raw_ci_low": raw_s["ci_low"],
                "raw_ci_high": raw_s["ci_high"],
                "clip_iqm": clip_s["estimate"],
                "acc_iqm": acc_s["estimate"],
                "acc_ci_low": acc_s["ci_low"],
                "acc_ci_high": acc_s["ci_high"],
            }
        )

    if rows:
        fig, ax = plt.subplots(figsize=(max(7.2, 0.9 * len(rows)), 4.2))
        labels = [f"{r['experiment']}\n{r['selector']}\nL={r['horizon_L']}" for r in rows]
        ests = [r["raw_iqm"] for r in rows]
        lo = [max(0.0, r["raw_iqm"] - r["raw_ci_low"]) for r in rows]
        hi = [max(0.0, r["raw_ci_high"] - r["raw_iqm"]) for r in rows]
        x = np.arange(len(rows))
        ax.bar(x, ests, yerr=[lo, hi], capsize=4, alpha=0.85, edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=20, ha="right")
        ax.set_ylabel("Raw Atari Return (IQM)")
        ax.set_title("Atari Experiment Summary")
        ax.grid(True, alpha=0.28)
        fig.tight_layout()
        fig.savefig(out_dir / "atari_exp_summary.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    return rows, cand_diag_tables


def build_markdown_report(
    dqn_rows: list[dict[str, Any]],
    wm_rows: list[dict[str, Any]],
    exp_rows: list[dict[str, Any]],
    cand_tables: dict[str, dict[str, dict[str, float]]],
) -> str:
    lines: list[str] = ["# Automated Experiment Feedback Report", ""]

    lines.append("## 1. Double-DQN Source Policies")
    if dqn_rows:
        lines.append("| Run | Status | Last Step | Best Raw | Final Raw | Final Clip |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for r in dqn_rows:
            lines.append(
                f"| `{r['run']}` | {r['status']} | {r['last_step']} | {r['best_raw']:.2f} | {r['final_raw']:.2f} | {r['final_clip']:.2f} |"
            )
    else:
        lines.append("_No DQN runs found._")
    lines.append("")

    lines.append("## 2. World Models ($H_i$)")
    if wm_rows:
        lines.append("| Run | Step-1 PSNR (dB) | Step-5 PSNR | Step-10 PSNR | Step-20 PSNR | Last-Step PSNR | Rew MAE | Horizon |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in wm_rows:
            lines.append(
                f"| `{r['run']}` | {r.get('psnr_step1', 0):.2f} | {r.get('psnr_step5', 0):.2f} | "
                f"{r.get('psnr_step10', 0):.2f} | {r.get('psnr_step20', 0):.2f} | "
                f"{r.get('psnr_step_last', 0):.2f} | {r.get('rew_mae_mean', 0):.4f} | {r.get('horizon_evaluated', 0)} |"
            )
    else:
        lines.append("_No World Model runs found._")
    lines.append("")

    lines.append("## 3. Atari N-to-1 Transfer Experiments")
    if exp_rows:
        lines.append("| Exp | Selector | L | Decoupled | Seeds | Raw Return IQM [95% CI] | Clip IQM | Accuracy IQM [95% CI] |")
        lines.append("|---|---|---:|---|---:|---:|---:|---:|")
        for r in exp_rows:
            lines.append(
                f"| `{r['experiment']}` | `{r['selector']}` | {r['horizon_L']} | {r['decoupled']} | {r['n_runs']} | "
                f"{r['raw_iqm']:.2f} [{r['raw_ci_low']:.2f}, {r['raw_ci_high']:.2f}] | {r['clip_iqm']:.2f} | "
                f"{r['acc_iqm']:.3f} [{r['acc_ci_low']:.3f}, {r['acc_ci_high']:.3f}] |"
            )
    else:
        lines.append("_No Atari transfer experiment runs found._")
    lines.append("")

    if cand_tables:
        lines.append("## 4. Per-Candidate Selector Diagnostics (for Hyperparameter Tuning)")
        for gid, ctable in cand_tables.items():
            lines.append(f"### `{gid}`")
            lines.append("| Candidate | `q_val` | `delta_corr` | `eps_s` | `eps_r` | `eps_d` | `eps_m` | `td_1step` | `score` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for cname, m in ctable.items():
                lines.append(
                    f"| `{cname}` | {m.get('q_val', 0):.3f} | {m.get('delta_corrected', 0):.3f} | "
                    f"{m.get('eps_s', 0):.4f} | {m.get('eps_r', 0):.4f} | {m.get('eps_d', 0):.4f} | "
                    f"{m.get('eps_m', 0):.4f} | {m.get('td_1step', 0):.3f} | {m.get('score', 0):.3f} |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze N-to-1 runs and generate feedback report")
    parser.add_argument("--runs-dir", type=str, default="runs")
    parser.add_argument("--out-dir", type=str, default="reports/latest")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dqn_rows = _analyze_dqn_runs(runs_dir, out_dir)
    wm_rows = _analyze_world_models(runs_dir, out_dir)
    exp_rows, cand_tables = _analyze_experiments(runs_dir, out_dir)

    md = build_markdown_report(dqn_rows, wm_rows, exp_rows, cand_tables)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    (out_dir / "summary_report.json").write_text(
        json.dumps(
            {
                "dqn": dqn_rows,
                "world_models": wm_rows,
                "experiments": exp_rows,
                "candidate_diagnostics": cand_tables,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Generated feedback report at {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
