"""Train adversarial Q_Bad_Consistent CNN via Fitted Q-Evaluation (FQE)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from n_to_1.agents.dqn import AtariReplayBuffer, DoubleDQNAgent
from n_to_1.agents.fqe import FittedQEvaluator
from n_to_1.envs.atari_wrappers import make_atari_env
from n_to_1.evaluation.logger import write_run_metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Q_Bad_Consistent via FQE on a weak fixed policy")
    parser.add_argument("--replay", type=str, default="", help="Optional replay.npz (for extra margin states or offline FQE)")
    parser.add_argument("--env-id", type=str, default="", help="Optional env ID to collect real pi_bad trajectories")
    parser.add_argument("--collect-steps", type=int, default=25_000)
    parser.add_argument("--collect-eps", type=float, default=0.05)
    parser.add_argument("--out-path", type=str, required=True, help="Output .pt checkpoint path")
    parser.add_argument("--bad-action", type=int, default=0, help="Constant bad action (0=NOOP)")
    parser.add_argument("--weak-q-ckpt", type=str, default="", help="Optional weak Q checkpoint to define pi_bad")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if not args.env_id and not args.replay:
        parser.error("At least one of --env-id or --replay must be specified.")

    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_run_metadata(out_p.parent, vars(args), filename="fqe_meta.json")

    fqe = FittedQEvaluator(num_actions=18, margin=args.margin, device=args.device)

    if args.weak_q_ckpt:
        weak_net = DoubleDQNAgent.load_q_network(args.weak_q_ckpt, device=args.device)

        def policy_fn(states: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return weak_net(states).argmax(dim=1)
    else:
        def policy_fn(states: torch.Tensor) -> torch.Tensor:
            return torch.full((states.shape[0],), args.bad_action, dtype=torch.long, device=states.device)

    replay_buf = AtariReplayBuffer.load(args.replay) if args.replay else None
    if args.env_id:
        env = make_atari_env(args.env_id, seed=args.seed + 777, clip_rewards=True, full_action_space=True)
        on_policy_buf = AtariReplayBuffer(capacity=args.collect_steps + 100)
        collect_rng = np.random.default_rng(args.seed + 777)
        obs, _ = env.reset()
        ep_start = True
        for _ in range(args.collect_steps):
            if collect_rng.random() < args.collect_eps:
                act = int(collect_rng.integers(18))
            elif args.weak_q_ckpt:
                s_t = torch.as_tensor(obs, device=args.device).unsqueeze(0)
                act = int(policy_fn(s_t).item())
            else:
                act = int(args.bad_action)
            next_obs, rew, term, trunc, step_info = env.step(act)
            done = bool(term or trunc)
            raw_r = float(step_info.get("raw_reward", rew))
            on_policy_buf.push(obs, act, float(rew), next_obs, done=done, raw_reward=raw_r, ep_start=ep_start)
            obs = env.reset()[0] if done else next_obs
            ep_start = done
        env.close()
        stats = fqe.train_on_buffer(
            on_policy_buf,
            policy_fn=policy_fn,
            num_steps=args.steps,
            seed=args.seed,
            extra_margin_buffer=replay_buf,
        )
    else:
        assert replay_buf is not None
        stats = fqe.train_on_buffer(replay_buf, policy_fn=policy_fn, num_steps=args.steps, seed=args.seed)
    torch.save(
        {
            "online_state_dict": fqe.q_net.state_dict(),
            "target_state_dict": fqe.target_net.state_dict(),
            "num_actions": 18,
            "dueling": False,
            "extra": {"type": "Q_Bad_Consistent", **stats},
        },
        out_p,
    )
    (out_p.parent / "fqe_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Saved Q_Bad_Consistent to {out_p} | stats={json.dumps(stats)}")


if __name__ == "__main__":
    main()
