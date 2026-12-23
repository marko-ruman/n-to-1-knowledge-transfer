"""Fast (~30s) UTIA probe evaluating existing source policies & WMs across ALE modes/difficulties."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from n_to_1.agents.dqn import DoubleDQNAgent
from n_to_1.envs.atari_wrappers import make_atari_env
from n_to_1.world_models.unet_world_model import AtariWorldModel


DEFAULT_PROBES = [
    ("PongNoFrameskip-v4", "pong", "runs/atari_wms/pong/world_model.pt", [(0, 0), (0, 2), (0, 3)]),
    ("BreakoutNoFrameskip-v4", "breakout", "runs/atari_wms/breakout/world_model.pt", [(0, 0), (0, 1)]),
    ("SpaceInvadersNoFrameskip-v4", "space_invaders", "runs/atari_wms/space_invaders_v2/world_model.pt", [(0, 0), (1, 0), (0, 1)]),
]


@torch.inference_mode()
def probe_variant(
    env_id: str,
    q_net: torch.nn.Module,
    wm_src: AtariWorldModel,
    wm_wrong: AtariWorldModel,
    mode: int,
    difficulty: int,
    episodes: int,
    device: str,
    seed: int = 0,
) -> dict:
    env = make_atari_env(
        env_id, seed=seed, clip_rewards=True, episodic_life=False, full_action_space=True, mode=mode, difficulty=difficulty
    )
    raw_rets: list[float] = []
    clip_rets: list[float] = []
    src_eps: list[float] = []
    wrong_eps: list[float] = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done = False
        r_raw = 0.0
        r_clip = 0.0
        while not done:
            a = q_net.act(obs, epsilon=0.01)
            nxt, r, term, trunc, info = env.step(a)
            done = bool(term or trunc)
            r_clip += float(r)
            r_raw += float(info.get("raw_reward", r))
            if len(src_eps) < 500:
                s_t = torch.as_tensor(obs, device=device).unsqueeze(0)
                a_t = torch.tensor([a], dtype=torch.long, device=device)
                r_t = torch.tensor([float(r)], dtype=torch.float32, device=device)
                sn_t = torch.as_tensor(nxt, device=device).unsqueeze(0)
                d_t = torch.tensor([1.0 if done else 0.0], dtype=torch.float32, device=device)
                es, er, ed = wm_src.predict_one_step_errors(s_t, a_t, r_t, sn_t, d_t)
                src_eps.append(float((5.0 * es + er + ed).item()))
                es_w, er_w, ed_w = wm_wrong.predict_one_step_errors(s_t, a_t, r_t, sn_t, d_t)
                wrong_eps.append(float((5.0 * es_w + er_w + ed_w).item()))
            obs = nxt
        raw_rets.append(r_raw)
        clip_rets.append(r_clip)
    env.close()
    return {
        "env_id": env_id,
        "mode": mode,
        "difficulty": difficulty,
        "mean_raw": float(np.mean(raw_rets)),
        "mean_clip": float(np.mean(clip_rets)),
        "src_eps_m": float(np.mean(src_eps)) if src_eps else 0.0,
        "wrong_eps_m": float(np.mean(wrong_eps)) if wrong_eps else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe ALE mode/difficulty zero-shot transfer gaps")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--out-dir", type=str, default="reports")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wrong_wm = AtariWorldModel.load("runs/atari_wms/bowling/world_model.pt", device=args.device)

    rows: list[dict] = []
    for env_id, slug, wm_path, variants in DEFAULT_PROBES:
        q_path = Path(f"runs/atari_sources/{slug}/q_best.pt")
        wm_p = Path(wm_path)
        if not q_path.exists() or not wm_p.exists():
            print(f"[SKIP] Missing {q_path} or {wm_p}")
            continue
        q_net = DoubleDQNAgent.load_q_network(q_path, device=args.device)
        wm_src = AtariWorldModel.load(wm_p, device=args.device)
        for m, d in variants:
            rec = probe_variant(env_id, q_net, wm_src, wrong_wm, m, d, args.episodes, args.device)
            rows.append(rec)
            print(
                f"{env_id:28s} m={m} d={d} | raw={rec['mean_raw']:7.2f} clip={rec['mean_clip']:6.2f} "
                f"| src_eps_m={rec['src_eps_m']:.4f} vs bowling_eps_m={rec['wrong_eps_m']:.4f}"
            )

    (out_dir / "ale_difficulty_probe.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md_lines = [
        "# ALE Mode / Difficulty Zero-Shot Transfer Probe",
        "",
        "| Environment | Mode | Diff | Mean Raw | Mean Clip | Source `eps_m` | Bowling `eps_m` | Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ratio = r["wrong_eps_m"] / max(r["src_eps_m"], 1e-6)
        md_lines.append(
            f"| `{r['env_id']}` | {r['mode']} | {r['difficulty']} | {r['mean_raw']:.2f} | {r['mean_clip']:.2f} "
            f"| {r['src_eps_m']:.4f} | {r['wrong_eps_m']:.4f} | {ratio:.1f}x |"
        )
    md = "\n".join(md_lines) + "\n"
    (out_dir / "ale_difficulty_probe.md").write_text(md, encoding="utf-8")
    print(f"\nSaved {out_dir / 'ale_difficulty_probe.md'}")


if __name__ == "__main__":
    main()
