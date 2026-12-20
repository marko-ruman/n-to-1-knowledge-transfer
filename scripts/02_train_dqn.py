"""Train Double-DQN on Atari (unified 18-action ALE space) and export checkpoints + replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from n_to_1.agents.dqn import AtariReplayBuffer, DoubleDQNAgent
from n_to_1.envs.atari_wrappers import make_atari_env
from n_to_1.evaluation.logger import JSONLLogger, write_run_metadata


def evaluate_agent(
    env_id: str, agent: DoubleDQNAgent, n_episodes: int = 10, seed: int = 1000
) -> tuple[float, float]:
    env = make_atari_env(env_id, seed=seed, clip_rewards=True, episodic_life=False, full_action_space=True)
    agent.online_net.eval()
    raw_rets = []
    clip_rets = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        r_raw = 0.0
        r_clip = 0.0
        while not done:
            a = agent.online_net.act(obs, epsilon=0.01)
            obs, rew, term, trunc, info = env.step(a)
            done = bool(term or trunc)
            r_clip += float(rew)
            r_raw += float(info.get("raw_reward", rew))
        raw_rets.append(r_raw)
        clip_rets.append(r_clip)
    env.close()
    return float(np.mean(raw_rets)), float(np.mean(clip_rets))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Double DQN on Atari (full_action_space=True)")
    parser.add_argument("--env-id", type=str, required=True, help="e.g., PongNoFrameskip-v4")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--learning-starts", type=int, default=50_000)
    parser.add_argument("--buffer-capacity", type=int, default=500_000)
    parser.add_argument("--max-save-replay", type=int, default=250_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--target-update-freq", type=int, default=250)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--loss-type", type=str, default="mse", choices=["mse", "huber"])
    parser.add_argument("--eps-decay-steps", type=int, default=500_000)
    parser.add_argument("--eps-end", type=float, default=0.02)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--partial-step", type=int, default=300_000, help="Fallback step to snapshot q_partial.pt")
    parser.add_argument(
        "--partial-target-raw",
        type=float,
        default=None,
        help="Snapshot q_partial.pt first time eval_raw >= this threshold",
    )
    parser.add_argument(
        "--stop-eval-raw",
        type=float,
        default=None,
        help="Early-stop after 2 consecutive evals >= threshold (once step >= 500k)",
    )
    parser.add_argument("--vanilla-dqn", action="store_true", help="Disable Double DQN")
    parser.add_argument("--dueling", action="store_true")
    parser.add_argument(
        "--wm-explore-steps",
        type=int,
        default=0,
        help="Optional post-training exploratory transitions to save to replay_explore.npz for world-model action coverage",
    )
    parser.add_argument("--wm-explore-eps", type=float, default=0.35)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(out_dir, vars(args))
    logger = JSONLLogger(out_dir / "metrics.jsonl")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    env = make_atari_env(
        args.env_id, seed=args.seed, clip_rewards=True, episodic_life=True, full_action_space=True
    )
    num_actions = env.action_space.n
    agent = DoubleDQNAgent(
        num_actions=num_actions,
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        target_update_freq=args.target_update_freq,
        double_dqn=not args.vanilla_dqn,
        dueling=args.dueling,
        n_step=args.n_step,
        loss_type=args.loss_type,
        adam_eps=args.adam_eps,
        device=args.device,
    )
    buffer = AtariReplayBuffer(capacity=args.buffer_capacity)

    partial_step = args.partial_step if args.partial_step <= args.total_steps else max(1, args.total_steps // 2)
    partial_saved = False
    consec_stop_hits = 0

    obs, _ = env.reset()
    ep_start = True
    ep_raw_ret = 0.0
    ep_clip_ret = 0.0
    ep_count = 0
    best_eval_raw = -float("inf")
    eval_history: list[dict] = []
    td_losses: list[float] = []
    mean_qs: list[float] = []

    pbar = tqdm(range(1, args.total_steps + 1), desc=f"DQN {args.env_id}")
    for step in pbar:
        frac = min(1.0, step / max(args.eps_decay_steps, 1))
        eps = 1.0 - frac * (1.0 - args.eps_end)
        action = agent.online_net.act(obs, epsilon=eps, rng=rng)
        next_obs, rew, term, trunc, info = env.step(action)
        done = bool(term or trunc)
        raw_r = float(info.get("raw_reward", rew))

        buffer.push(obs, action, float(rew), next_obs, done, raw_reward=raw_r, ep_start=ep_start)
        ep_raw_ret += raw_r
        ep_clip_ret += float(rew)
        obs = next_obs
        ep_start = False

        if done:
            ep_count += 1
            logger.log(
                {
                    "type": "episode",
                    "episode": ep_count,
                    "step": step,
                    "ep_raw": ep_raw_ret,
                    "ep_clip": ep_clip_ret,
                    "eps": round(eps, 4),
                }
            )
            obs, _ = env.reset()
            ep_start = True
            ep_raw_ret = 0.0
            ep_clip_ret = 0.0

        if (
            step >= args.learning_starts
            and step % args.train_freq == 0
            and len(buffer) >= max(args.batch_size, args.n_step + 2)
        ):
            loss_val = agent.update_step(buffer, rng=rng)
            td_losses.append(loss_val)
            mean_qs.append(agent.last_mean_q)

        if args.partial_target_raw is None and step == partial_step and not partial_saved:
            agent.save_checkpoint(out_dir / "q_partial.pt", extra={"step": step, "env_id": args.env_id})
            partial_saved = True

        if step % args.eval_every == 0 or step == args.total_steps:
            raw_mean, clip_mean = evaluate_agent(
                args.env_id, agent, n_episodes=args.eval_episodes, seed=args.seed + 9000
            )
            if raw_mean >= best_eval_raw:
                best_eval_raw = raw_mean
                agent.save_checkpoint(
                    out_dir / "q_best.pt",
                    extra={"step": step, "eval_raw_return": raw_mean, "eval_clip_return": clip_mean},
                )
            if args.partial_target_raw is not None and not partial_saved and raw_mean >= args.partial_target_raw:
                agent.save_checkpoint(
                    out_dir / "q_partial.pt",
                    extra={"step": step, "eval_raw_return": raw_mean, "env_id": args.env_id},
                )
                partial_saved = True

            mean_td = float(np.mean(td_losses)) if td_losses else 0.0
            mean_q = float(np.mean(mean_qs)) if mean_qs else 0.0
            td_losses.clear()
            mean_qs.clear()
            buf_pos_rew = int(np.sum(buffer.rewards[: len(buffer)] > 0.0))

            rec = {
                "step": step,
                "eval_raw_return": raw_mean,
                "eval_clip_return": clip_mean,
                "best_eval_raw": best_eval_raw,
                "mean_td_loss": mean_td,
                "mean_q": mean_q,
                "buf_pos_rew": buf_pos_rew,
                "eps": round(eps, 4),
            }
            eval_history.append(rec)
            logger.log({"type": "eval", **rec})
            pbar.set_postfix(
                {
                    "eval_raw": f"{raw_mean:.2f}",
                    "best": f"{best_eval_raw:.2f}",
                    "q": f"{mean_q:.2f}",
                    "posR": buf_pos_rew,
                }
            )

            if args.stop_eval_raw is not None and step >= min(500_000, args.total_steps // 2):
                if raw_mean >= args.stop_eval_raw:
                    consec_stop_hits += 1
                    if consec_stop_hits >= 2:
                        print(
                            f"\nEarly stopping {args.env_id} at step {step}: eval_raw={raw_mean:.2f} >= {args.stop_eval_raw}"
                        )
                        break
                else:
                    consec_stop_hits = 0

    agent.save_checkpoint(out_dir / "q_final.pt", extra={"step": step, "env_id": args.env_id})
    if not partial_saved and not (out_dir / "q_partial.pt").exists():
        agent.save_checkpoint(out_dir / "q_partial.pt", extra={"step": step, "env_id": args.env_id})
    buffer.save(out_dir / "replay.npz", max_transitions=args.max_save_replay)
    (out_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")

    if args.wm_explore_steps > 0:
        best_ckpt = out_dir / "q_best.pt"
        explore_net = (
            DoubleDQNAgent.load_q_network(best_ckpt, device=args.device)
            if best_ckpt.exists()
            else agent.online_net
        )
        explore_net.eval()
        exp_buf = AtariReplayBuffer(capacity=args.wm_explore_steps + 100)
        exp_rng = np.random.default_rng(args.seed + 5000)
        obs_e, _ = env.reset()
        ep_start_e = True
        for _ in tqdm(range(args.wm_explore_steps), desc=f"Explore WM {args.env_id}"):
            act_e = explore_net.act(obs_e, epsilon=args.wm_explore_eps, rng=exp_rng)
            next_obs_e, rew_e, term_e, trunc_e, info_e = env.step(act_e)
            done_e = bool(term_e or trunc_e)
            raw_r_e = float(info_e.get("raw_reward", rew_e))
            exp_buf.push(obs_e, act_e, float(rew_e), next_obs_e, done_e, raw_reward=raw_r_e, ep_start=ep_start_e)
            obs_e = env.reset()[0] if done_e else next_obs_e
            ep_start_e = done_e
        exp_buf.save(out_dir / "replay_explore.npz")
        print(f"Saved {len(exp_buf)} exploratory transitions (eps={args.wm_explore_eps}) to {out_dir / 'replay_explore.npz'}")

    env.close()


if __name__ == "__main__":
    main()
