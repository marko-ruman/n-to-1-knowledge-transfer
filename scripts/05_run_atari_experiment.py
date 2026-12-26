"""Unified Atari N-to-1 Transfer Experiment Runner (Exp 1A/1B, 2A/2B, 3) with streaming logs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from n_to_1.agents.dqn import AtariReplayBuffer, DoubleDQNAgent
from n_to_1.envs.atari_wrappers import SwitchingAtariEnv, make_atari_env
from n_to_1.evaluation.logger import JSONLLogger, write_run_metadata
from n_to_1.selection.criteria import build_selector
from n_to_1.types import CandidateSkill, SelectionConfig, Transition
from n_to_1.world_models.trainer import WorldModelTrainer
from n_to_1.world_models.unet_world_model import AtariWorldModel


PONG_FLIP_PERM = [0, 1, 5, 4, 3, 2, 9, 8, 7, 6, 13, 12, 11, 10, 17, 16, 15, 14]


class BiasShiftedQ(nn.Module):
    """Wraps a Q-network and adds constant hallucination bias +B (for Q_Overoptimistic)."""

    def __init__(self, base: nn.Module, bias: float) -> None:
        super().__init__()
        self.base = base
        self.bias = float(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.bias


class ActionPermutedQ(nn.Module):
    """Wraps a Q-network so Q'(s, a) = Q(s, perm[a]) (for exact involution action-swap tasks)."""

    def __init__(self, base: nn.Module, perm: Sequence[int]) -> None:
        super().__init__()
        self.base = base
        self.register_buffer("perm_idx", torch.tensor(list(perm), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)[:, self.perm_idx]


class ActionPermutedWM(nn.Module):
    """Wraps a world model so H'(s, a) = H(s, perm[a]) (coupled with ActionPermutedQ)."""

    def __init__(self, base: AtariWorldModel, perm: Sequence[int], name: str = "H_perm") -> None:
        super().__init__()
        self.base = base
        self.name = name
        self.register_buffer("perm_idx", torch.tensor(list(perm), dtype=torch.long))

    def _map_action(self, action: torch.Tensor) -> torch.Tensor:
        return self.perm_idx[action.long()]

    def forward(
        self, state: torch.Tensor, action: torch.Tensor, clamp_output: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.base(state, self._map_action(action), clamp_output=clamp_output)

    def step(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.base.step(state, self._map_action(action))

    def predict_one_step_errors(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_state: torch.Tensor,
        done: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.base.predict_one_step_errors(
            state, self._map_action(action), reward, next_state, done
        )


def _load_q(path: str, device: str) -> nn.Module:
    return DoubleDQNAgent.load_q_network(path, device=device)


def _load_wm(path: str, device: str, name: str) -> AtariWorldModel:
    m = AtariWorldModel.load(path, device=device)
    m.name = name
    return m


def run_atari_eval_episodes(
    env,
    candidates: list[CandidateSkill],
    selector,
    n_episodes: int,
    oracle_fn,
    rng: np.random.Generator,
    ep_logger: JSONLLogger | None = None,
    epsilon: float = 0.01,
    eps_end: float | None = None,
    eps_decay_steps: int = 1,
    max_steps: int = 0,
    q0_agent: DoubleDQNAgent | None = None,
    q0_buffer: AtariReplayBuffer | None = None,
    h0_trainer: WorldModelTrainer | None = None,
    q0_index: int | None = None,
    q0_train_freq: int = 4,
    q0_eval_every: int = 0,
    q0_eval_env_id: str = "",
    q0_eval_mode: int | None = None,
    q0_eval_difficulty: int | None = None,
    h0_update_every: int = 16,
    h0_multistep: bool = False,
    q0_explore_ep_start: float = 0.0,
    q0_explore_ep_end: float = 0.0,
    q0_explore_ep_decay_steps: int = 1,
    q0_action_eps_start: float = -1.0,
    q0_action_eps_end: float = 0.02,
    q0_action_eps_decay_steps: int = 1,
) -> dict:
    recent: list[Transition] = []
    raw_returns = []
    clip_returns = []
    oracle_accs = []
    q0_fracs = []
    exploit_raw_returns: list[float] = []
    exploit_q0_fracs: list[float] = []
    explore_ep_flags: list[bool] = []
    q0_eval_history: list[dict[str, float]] = []
    use_explore_ep = q0_index is not None and (q0_explore_ep_start > 0.0 or q0_explore_ep_end > 0.0)
    total_steps = 0
    next_q0_eval = int(q0_eval_every) if q0_eval_every > 0 else 0
    h0_every = max(1, int(h0_update_every)) if h0_multistep else 8
    q0_every = max(1, int(q0_train_freq))

    diag_fields = (
        "q_val",
        "delta_raw",
        "delta_corrected",
        "eps_s",
        "eps_r",
        "eps_d",
        "eps_m",
        "td_1step",
        "score",
    )

    for ep in range(n_episodes):
        if max_steps > 0 and total_steps >= max_steps:
            break
        obs, info = env.reset()
        done = False
        ep_raw = 0.0
        ep_clip = 0.0
        hits = 0
        q0_hits = 0
        ep_steps = 0
        ep_start = True
        oracle_idx = oracle_fn(ep, info)

        if use_explore_ep:
            efrac = min(1.0, float(total_steps) / float(max(q0_explore_ep_decay_steps, 1)))
            cur_explore_prob = float(q0_explore_ep_start) + efrac * (
                float(q0_explore_ep_end) - float(q0_explore_ep_start)
            )
            is_explore_ep = bool(rng.random() < cur_explore_prob)
        else:
            is_explore_ep = False

        sel_counts: dict[str, int] = {c.name: 0 for c in candidates}
        diag_accum: dict[str, dict[str, list[float]]] = {
            c.name: defaultdict(list) for c in candidates
        }

        while not done:
            if is_explore_ep:
                chosen_idx = int(q0_index)
            elif len(recent) >= selector.config.batch_M:
                res = selector.select(candidates, recent, oracle_index=oracle_idx)
                chosen_idx = res.selected_index
                for d in res.diagnostics:
                    for field in diag_fields:
                        diag_accum[d.name][field].append(float(getattr(d, field)))
            else:
                chosen_idx = int(rng.integers(len(candidates)))

            sel_counts[candidates[chosen_idx].name] += 1
            if chosen_idx == oracle_idx:
                hits += 1
            if q0_index is not None and chosen_idx == q0_index:
                q0_hits += 1

            q_net = candidates[chosen_idx].q_fn
            if q0_index is not None and chosen_idx == q0_index and q0_action_eps_start >= 0.0:
                qfrac = min(1.0, float(total_steps) / float(max(q0_action_eps_decay_steps, 1)))
                cur_eps = float(q0_action_eps_start) + qfrac * (
                    float(q0_action_eps_end) - float(q0_action_eps_start)
                )
            elif eps_end is not None:
                frac = min(1.0, float(total_steps) / float(max(eps_decay_steps, 1)))
                cur_eps = float(epsilon) + frac * (float(eps_end) - float(epsilon))
            else:
                cur_eps = float(epsilon)
            if rng.random() < cur_eps:
                action = int(rng.integers(18))
            else:
                with torch.no_grad():
                    dev = next(q_net.parameters()).device
                    s_t = torch.as_tensor(obs, device=dev).unsqueeze(0)
                    action = int(q_net(s_t).argmax(dim=1).item())

            next_obs, rew, term, trunc, step_info = env.step(action)
            done = bool(term or trunc)
            raw_r = float(step_info.get("raw_reward", rew))

            tr = Transition(state=obs, action=action, reward=float(rew), next_state=next_obs, done=done)
            recent.append(tr)
            if len(recent) > max(32, selector.config.batch_M * 4):
                recent.pop(0)

            selector.observe_reward(chosen_idx, float(rew), done)

            if q0_agent is not None and q0_buffer is not None:
                q0_buffer.push(obs, action, float(rew), next_obs, done, raw_reward=raw_r, ep_start=ep_start)
                if len(q0_buffer) >= 1000 and total_steps % q0_every == 0:
                    q0_agent.update_step(q0_buffer, rng=rng)
            if h0_trainer is not None and total_steps % h0_every == 0:
                if h0_multistep:
                    prog = float(total_steps) / float(max(max_steps if max_steps > 0 else 500_000, 1))
                    if prog < 0.20:
                        k_roll, p_ss = 1, 0.0
                    elif prog < 0.50:
                        k_roll, p_ss = 4, 0.30
                    else:
                        k_roll, p_ss = 8, 0.60
                    if q0_buffer is not None and len(q0_buffer) >= max(1000, k_roll + 5):
                        h0_trainer.train_step_from_buffer(
                            q0_buffer, batch_size=16, rollout_k=k_roll, p_scheduled_sampling=p_ss, rng=rng
                        )
                        h0_trainer.model.eval()
                    elif len(recent) >= 4:
                        h0_trainer.update_online(recent[-4:], grad_steps=1)
                else:
                    if q0_buffer is not None and len(q0_buffer) >= 1000:
                        h0_trainer.train_step_from_buffer(
                            q0_buffer, batch_size=16, rollout_k=1, p_scheduled_sampling=0.0, rng=rng
                        )
                        h0_trainer.model.eval()
                    elif len(recent) >= 4:
                        h0_trainer.update_online(recent[-4:], grad_steps=1)

            ep_raw += raw_r
            ep_clip += float(rew)
            obs = next_obs
            ep_start = False
            ep_steps += 1
            total_steps += 1

            if (
                next_q0_eval > 0
                and q0_agent is not None
                and q0_eval_env_id
                and total_steps >= next_q0_eval
            ):
                eval_env = make_atari_env(
                    q0_eval_env_id,
                    seed=1000 + next_q0_eval,
                    clip_rewards=True,
                    episodic_life=False,
                    full_action_space=True,
                    mode=q0_eval_mode,
                    difficulty=q0_eval_difficulty,
                )
                q0_agent.online_net.eval()
                eval_raws: list[float] = []
                eval_clips: list[float] = []
                for _ in range(5):
                    e_obs, _ = eval_env.reset()
                    e_done = False
                    er_raw = 0.0
                    er_clip = 0.0
                    while not e_done:
                        e_a = q0_agent.online_net.act(e_obs, epsilon=0.01)
                        e_obs, e_r, e_term, e_trunc, e_info = eval_env.step(e_a)
                        e_done = bool(e_term or e_trunc)
                        er_clip += float(e_r)
                        er_raw += float(e_info.get("raw_reward", e_r))
                    eval_raws.append(er_raw)
                    eval_clips.append(er_clip)
                eval_env.close()
                rec_eval = {
                    "step": int(total_steps),
                    "q0_eval_raw": float(np.mean(eval_raws)),
                    "q0_eval_clip": float(np.mean(eval_clips)),
                }
                q0_eval_history.append(rec_eval)
                if ep_logger is not None:
                    ep_logger.log({"type": "q0_eval", **rec_eval})
                next_q0_eval += int(q0_eval_every)

        acc = hits / max(ep_steps, 1)
        q0_f = q0_hits / max(ep_steps, 1)
        raw_returns.append(ep_raw)
        clip_returns.append(ep_clip)
        oracle_accs.append(acc)
        q0_fracs.append(q0_f)
        explore_ep_flags.append(is_explore_ep)
        if not is_explore_ep:
            exploit_raw_returns.append(ep_raw)
            exploit_q0_fracs.append(q0_f)

        cand_means: dict[str, dict[str, float]] = {}
        for cname, buckets in diag_accum.items():
            if buckets:
                cand_means[cname] = {k: float(np.mean(v)) for k, v in buckets.items()}

        if ep_logger is not None:
            ep_logger.log(
                {
                    "episode": ep + 1,
                    "raw_return": ep_raw,
                    "clip_return": ep_clip,
                    "oracle_acc": acc,
                    "q0_frac": q0_f,
                    "explore_ep": is_explore_ep,
                    "steps": ep_steps,
                    "active_task_idx": int(info.get("active_task_idx", oracle_idx)),
                    "selection_counts": sel_counts,
                    "candidate_means": cand_means,
                }
            )

    out_dict: dict = {
        "raw_returns": raw_returns,
        "clip_returns": clip_returns,
        "oracle_accs": oracle_accs,
        "q0_fracs": q0_fracs,
        "q0_eval_history": q0_eval_history,
    }
    if q0_explore_ep_start > 0.0 or q0_explore_ep_end > 0.0:
        out_dict["explore_ep_flags"] = explore_ep_flags
        out_dict["exploit_raw_returns"] = exploit_raw_returns
        out_dict["exploit_q0_fracs"] = exploit_q0_fracs
    return out_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Atari N-to-1 Transfer Experiments")
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=["exp1a", "exp1b", "exp2a", "exp2a_hard", "exp2b", "exp3", "exp5"],
    )
    parser.add_argument("--selector", type=str, default="value_aware_lcb")
    parser.add_argument("--horizon-L", type=int, default=20, help="Arbitrary rollout horizon L >= 1")
    parser.add_argument("--batch-M", type=int, default=8)
    parser.add_argument("--w-M", type=float, default=6.0)
    parser.add_argument("--w-s", type=float, default=5.0)
    parser.add_argument("--w-r", type=float, default=1.0)
    parser.add_argument("--w-d", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.25)
    parser.add_argument("--select-every-k", type=int, default=1)
    parser.add_argument("--bandit-window", type=int, default=50)
    parser.add_argument("--bandit-c", type=float, default=1.0)
    parser.add_argument("--top-k-filter", type=int, default=2)
    parser.add_argument("--filter-eps-tol", type=float, default=None)
    parser.add_argument("--jsrl-init-horizon", type=int, default=400)
    parser.add_argument("--jsrl-horizon-step", type=int, default=50)
    parser.add_argument("--jsrl-eval-episodes", type=int, default=10)
    parser.add_argument("--env-mode", type=int, default=None)
    parser.add_argument("--env-difficulty", type=int, default=None)
    parser.add_argument("--exp5-with-scratch", action="store_true", help="Include online Q_Scratch in Exp 5 cross-difficulty transfer")
    parser.add_argument("--fixed-index", type=int, default=0, help="Candidate index when --selector fixed")
    parser.add_argument("--decoupled", action="store_true")
    parser.add_argument("--no-scale-model-penalty", action="store_true")
    parser.add_argument("--online-h0", action="store_true", help="Learn H_0 online in Exp 3 instead of using pre-trained H_0")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=0, help="Stop launching new episodes once total_steps >= max_steps (0=unlimited)")
    parser.add_argument("--exp3-eps-start", type=float, default=0.05)
    parser.add_argument("--exp3-eps-end", type=float, default=0.05)
    parser.add_argument("--exp3-eps-decay-steps", type=int, default=1)
    parser.add_argument("--q0-explore-ep-start", type=float, default=0.0)
    parser.add_argument("--q0-explore-ep-end", type=float, default=0.0)
    parser.add_argument("--q0-explore-ep-decay-steps", type=int, default=1)
    parser.add_argument("--q0-action-eps-start", type=float, default=-1.0)
    parser.add_argument("--q0-action-eps-end", type=float, default=0.02)
    parser.add_argument("--q0-action-eps-decay-steps", type=int, default=1)
    parser.add_argument("--q0-buffer-capacity", type=int, default=200_000)
    parser.add_argument("--q0-train-freq", type=int, default=4)
    parser.add_argument("--q0-lr", type=float, default=1e-4)
    parser.add_argument("--q0-n-step", type=int, default=3)
    parser.add_argument("--q0-loss", type=str, default="mse", choices=["mse", "huber"])
    parser.add_argument("--q0-target-update", type=int, default=250)
    parser.add_argument("--q0-eval-every", type=int, default=0)
    parser.add_argument("--h0-multistep", action="store_true", help="Enable multi-step curriculum + AMP + cosine LR for online H_0 in Exp 3")
    parser.add_argument("--h0-update-every", type=int, default=16)
    parser.add_argument("--switch-every", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-path", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # Asset paths
    parser.add_argument("--target-env", type=str, default="PongNoFrameskip-v4")
    parser.add_argument("--q-opt", type=str, default="")
    parser.add_argument("--q-partial", type=str, default="")
    parser.add_argument("--q-other", type=str, default="")
    parser.add_argument("--q-bad-cons", type=str, default="")
    parser.add_argument("--h-target", type=str, default="")
    parser.add_argument("--h-other", type=str, default="")
    # Exp 2 multi-task lists
    parser.add_argument(
        "--switch-envs",
        nargs="+",
        default=["PongNoFrameskip-v4", "SpaceInvadersNoFrameskip-v4", "StarGunnerNoFrameskip-v4"],
    )
    parser.add_argument("--switch-qs", nargs="+", default=[])
    parser.add_argument("--switch-partial-qs", nargs="+", default=[])
    parser.add_argument("--switch-hs", nargs="+", default=[])
    args = parser.parse_args()

    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_run_metadata(out_p.parent, vars(args), filename=f"{out_p.stem}_meta.json")
    ep_logger = JSONLLogger(out_p.parent / f"{out_p.stem}_episodes.jsonl")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = SelectionConfig(
        horizon_L=args.horizon_L,
        batch_M=args.batch_M,
        w_M=args.w_M,
        w_s=args.w_s,
        w_r=args.w_r,
        w_d=args.w_d,
        beta=args.beta,
        coupled=not args.decoupled,
        scale_model_penalty=not args.no_scale_model_penalty,
        select_every_k=args.select_every_k,
        bandit_window=args.bandit_window,
        bandit_c=args.bandit_c,
        top_k_filter=args.top_k_filter,
        filter_eps_tol=args.filter_eps_tol,
        jsrl_init_horizon=args.jsrl_init_horizon,
        jsrl_horizon_step=args.jsrl_horizon_step,
        jsrl_eval_episodes=args.jsrl_eval_episodes,
    )
    if args.selector.lower() == "fixed":
        sel = build_selector(
            args.selector, cfg, seed=args.seed, fixed_index=args.fixed_index, label=f"fixed_{args.fixed_index}"
        )
    elif args.selector.lower() == "jsrl":
        exp_idx = (len(args.switch_qs) if args.exp5_with_scratch else 0) if args.experiment == "exp5" else 1
        sel = build_selector(args.selector, cfg, seed=args.seed, guide_index=0, explore_index=exp_idx)
    else:
        sel = build_selector(args.selector, cfg, seed=args.seed)

    q0_agent = None
    q0_buffer = None
    h0_trainer = None
    q0_index = None

    if args.experiment in ("exp1a", "exp1b"):
        env = make_atari_env(args.target_env, seed=args.seed, clip_rewards=True, full_action_space=True)
        h_tgt = _load_wm(args.h_target, args.device, "H_target")
        h_oth = _load_wm(args.h_other, args.device, "H_other")
        q_opt = _load_q(args.q_opt, args.device)
        q_part = _load_q(args.q_partial, args.device)
        from n_to_1.agents.dqn import NatureQNetwork

        q_rand = NatureQNetwork(4, 18).to(args.device).eval()
        q_oth = _load_q(args.q_other, args.device)

        candidates = [
            CandidateSkill("Q_Optimal", q_opt, h_tgt),
            CandidateSkill("Q_Partial", q_part, h_tgt),
            CandidateSkill("Q_Random", q_rand, h_tgt),
            CandidateSkill("Q_Other", q_oth, h_oth),
        ]
        if args.experiment == "exp1b":
            q_bad = _load_q(args.q_bad_cons, args.device)
            q_over = BiasShiftedQ(q_part, bias=50.0).to(args.device).eval()
            candidates.append(CandidateSkill("Q_Bad_Consistent", q_bad, h_tgt))
            candidates.append(CandidateSkill("Q_Overoptimistic", q_over, h_tgt))

        res = run_atari_eval_episodes(
            env, candidates, sel, args.episodes, lambda ep, info: 0, rng, ep_logger=ep_logger, max_steps=args.max_steps
        )
        env.close()

    elif args.experiment in ("exp2a", "exp2a_hard", "exp2b"):
        if args.experiment == "exp2b":
            env_ids = [args.target_env, args.target_env]
            action_maps = [list(range(18)), PONG_FLIP_PERM]
            env = SwitchingAtariEnv(
                env_ids, switch_every_episodes=args.switch_every, seed=args.seed, action_maps=action_maps
            )
            q0_path = args.q_opt if args.q_opt else args.switch_qs[0]
            h0_path = args.h_target if args.h_target else args.switch_hs[0]
            q0 = _load_q(q0_path, args.device)
            h0 = _load_wm(h0_path, args.device, "H_normal")
            candidates = [
                CandidateSkill("Q_Normal", q0, h0),
                CandidateSkill(
                    "Q_Flipped",
                    ActionPermutedQ(q0, PONG_FLIP_PERM).to(args.device).eval(),
                    ActionPermutedWM(h0, PONG_FLIP_PERM, name="H_flipped").to(args.device).eval(),
                ),
            ]
        elif args.experiment == "exp2a_hard":
            env = SwitchingAtariEnv(
                args.switch_envs, switch_every_episodes=args.switch_every, seed=args.seed
            )
            h_models = [_load_wm(hp, args.device, f"H{i}") for i, hp in enumerate(args.switch_hs)]
            candidates = [
                CandidateSkill(f"Q_Opt_Task{i}", _load_q(qp, args.device), h_models[i])
                for i, qp in enumerate(args.switch_qs)
            ] + [
                CandidateSkill(f"Q_Part_Task{i}", _load_q(pp, args.device), h_models[i])
                for i, pp in enumerate(args.switch_partial_qs)
            ]
        else:
            env = SwitchingAtariEnv(
                args.switch_envs, switch_every_episodes=args.switch_every, seed=args.seed
            )
            candidates = [
                CandidateSkill(f"Q_Task{i}", _load_q(qp, args.device), _load_wm(hp, args.device, f"H{i}"))
                for i, (qp, hp) in enumerate(zip(args.switch_qs, args.switch_hs))
            ]
        res = run_atari_eval_episodes(
            env,
            candidates,
            sel,
            args.episodes,
            lambda ep, info: int(info["active_task_idx"]),
            rng,
            ep_logger=ep_logger,
            max_steps=args.max_steps,
        )
        env.close()

    elif args.experiment == "exp5":
        # Cross-difficulty / cross-mode ALE transfer (NO optimal policy for target in source library)
        env = make_atari_env(
            args.target_env,
            seed=args.seed,
            clip_rewards=True,
            full_action_space=True,
            mode=args.env_mode,
            difficulty=args.env_difficulty,
        )
        candidates = [
            CandidateSkill(f"Q_Src{i}", _load_q(qp, args.device), _load_wm(hp, args.device, f"H_Src{i}"))
            for i, (qp, hp) in enumerate(zip(args.switch_qs, args.switch_hs))
        ]
        if args.exp5_with_scratch:
            q0_agent = DoubleDQNAgent(
                num_actions=18,
                lr=args.q0_lr,
                target_update_freq=args.q0_target_update,
                n_step=args.q0_n_step,
                loss_type=args.q0_loss,
                adam_eps=1e-8,
                device=args.device,
            )
            q0_buffer = AtariReplayBuffer(capacity=args.q0_buffer_capacity)
            if args.online_h0:
                h0 = AtariWorldModel(num_actions=18, base_channels=32, name="H0_online").to(args.device)
                if args.h0_multistep:
                    h0_total_steps = max(10_000, (args.max_steps or 500_000) // max(1, args.h0_update_every))
                    h0_trainer = WorldModelTrainer(
                        h0,
                        total_steps=h0_total_steps,
                        amp_mode="auto",
                        reward_class_weights=(1.5, 0.8, 1.5),
                        device=args.device,
                    )
                else:
                    h0_trainer = WorldModelTrainer(h0, device=args.device)
            else:
                h0 = candidates[0].env_model
            candidates.append(CandidateSkill("Q_Scratch", q0_agent.online_net, h0))
            q0_index = len(candidates) - 1
            res = run_atari_eval_episodes(
                env,
                candidates,
                sel,
                args.episodes,
                lambda ep, info: q0_index,
                rng,
                ep_logger=ep_logger,
                epsilon=args.exp3_eps_start,
                eps_end=args.exp3_eps_end,
                eps_decay_steps=args.exp3_eps_decay_steps,
                max_steps=args.max_steps,
                q0_agent=q0_agent,
                q0_buffer=q0_buffer,
                h0_trainer=h0_trainer,
                q0_index=q0_index,
                q0_train_freq=args.q0_train_freq,
                q0_eval_every=args.q0_eval_every,
                q0_eval_env_id=args.target_env,
                q0_eval_mode=args.env_mode,
                q0_eval_difficulty=args.env_difficulty,
                h0_update_every=args.h0_update_every,
                h0_multistep=args.h0_multistep,
                q0_explore_ep_start=args.q0_explore_ep_start,
                q0_explore_ep_end=args.q0_explore_ep_end,
                q0_explore_ep_decay_steps=args.q0_explore_ep_decay_steps,
                q0_action_eps_start=args.q0_action_eps_start,
                q0_action_eps_end=args.q0_action_eps_end,
                q0_action_eps_decay_steps=args.q0_action_eps_decay_steps,
            )
        else:
            res = run_atari_eval_episodes(
                env,
                candidates,
                sel,
                args.episodes,
                lambda ep, info: 0,
                rng,
                ep_logger=ep_logger,
                max_steps=args.max_steps,
            )
        env.close()

    else:  # exp3
        env = make_atari_env(
            args.target_env,
            seed=args.seed,
            clip_rewards=True,
            full_action_space=True,
            mode=args.env_mode,
            difficulty=args.env_difficulty,
        )
        h_tgt = _load_wm(args.h_target, args.device, "H_source")
        q_part = _load_q(args.q_partial, args.device)
        q0_agent = DoubleDQNAgent(
            num_actions=18,
            lr=args.q0_lr,
            target_update_freq=args.q0_target_update,
            n_step=args.q0_n_step,
            loss_type=args.q0_loss,
            adam_eps=1e-8,
            device=args.device,
        )
        q0_buffer = AtariReplayBuffer(capacity=args.q0_buffer_capacity)

        if args.online_h0:
            h0 = AtariWorldModel(num_actions=18, base_channels=32, name="H0_online").to(args.device)
            if args.h0_multistep:
                h0_total_steps = max(10_000, (args.max_steps or 500_000) // max(1, args.h0_update_every))
                h0_trainer = WorldModelTrainer(
                    h0,
                    total_steps=h0_total_steps,
                    amp_mode="auto",
                    reward_class_weights=(1.5, 0.8, 1.5),
                    device=args.device,
                )
            else:
                h0_trainer = WorldModelTrainer(h0, device=args.device)
        else:
            h0 = h_tgt

        candidates = [
            CandidateSkill("Q_Partial", q_part, h_tgt),
            CandidateSkill("Q_Scratch", q0_agent.online_net, h0),
        ]
        q0_index = 1
        res = run_atari_eval_episodes(
            env,
            candidates,
            sel,
            args.episodes,
            lambda ep, info: 1,
            rng,
            ep_logger=ep_logger,
            epsilon=args.exp3_eps_start,
            eps_end=args.exp3_eps_end,
            eps_decay_steps=args.exp3_eps_decay_steps,
            max_steps=args.max_steps,
            q0_agent=q0_agent,
            q0_buffer=q0_buffer,
            h0_trainer=h0_trainer,
            q0_index=q0_index,
            q0_train_freq=args.q0_train_freq,
            q0_eval_every=args.q0_eval_every,
            q0_eval_env_id=args.target_env,
            q0_eval_mode=args.env_mode,
            q0_eval_difficulty=args.env_difficulty,
            h0_update_every=args.h0_update_every,
            h0_multistep=args.h0_multistep,
        )
        env.close()

    if hasattr(sel, "rollouts_total_possible") and getattr(sel, "rollouts_total_possible", 0) > 0:
        res["two_stage_rollouts_executed"] = int(sel.rollouts_executed)
        res["two_stage_rollouts_possible"] = int(sel.rollouts_total_possible)
        res["two_stage_rollout_ratio"] = float(sel.rollouts_executed) / float(sel.rollouts_total_possible)

    out_p.write_text(json.dumps({"args": vars(args), "results": res}, indent=2), encoding="utf-8")
    print(
        f"Saved {args.experiment} ({args.selector}, L={args.horizon_L}) -> {out_p} | "
        f"mean_raw={np.mean(res['raw_returns']):.2f}, acc={np.mean(res['oracle_accs']):.3f}"
    )


if __name__ == "__main__":
    main()
