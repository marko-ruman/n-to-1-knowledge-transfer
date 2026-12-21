"""Train SimPLe-style Residual U-Net Atari World Model H_i on saved replay data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from n_to_1.agents.dqn import AtariReplayBuffer
from n_to_1.evaluation.logger import JSONLLogger, write_run_metadata
from n_to_1.world_models.trainer import WorldModelTrainer
from n_to_1.world_models.unet_world_model import AtariWorldModel


def _psnr_summary(diag: dict[str, list[float]]) -> dict[str, float]:
    psnrs = diag["psnr"]
    rmaes = diag["reward_mae"]

    def _at(idx: int) -> float:
        return float(psnrs[min(idx, len(psnrs) - 1)])

    return {
        "psnr_step1": _at(0),
        "psnr_step5": _at(4),
        "psnr_step10": _at(9),
        "psnr_step20": _at(19),
        "psnr_step_last": float(psnrs[-1]),
        "rew_mae_mean": float(np.mean(rmaes)),
        "horizon_evaluated": len(psnrs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AtariWorldModel H_i from replay.npz")
    parser.add_argument("--replay", type=str, required=True, help="Path to replay.npz")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--name", type=str, default="H_model")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-steps", type=int, default=60_000)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument(
        "--arch-version",
        type=str,
        default="v1",
        choices=["v1", "v2"],
        help="v1=baseline U-Net, v2=CoordConv + bottleneck self-attention + multi-scale reward head",
    )
    parser.add_argument("--motion-weight", type=float, default=8.0)
    parser.add_argument("--foreground-weight", type=float, default=0.0)
    parser.add_argument("--static-clip", type=float, default=0.005)
    parser.add_argument("--smooth-l1-beta", type=float, default=0.02)
    parser.add_argument("--bptt-chunk", type=int, default=1)
    parser.add_argument(
        "--reward-class-weights",
        type=str,
        default="2.5,0.5,2.5",
        help="Comma-separated CE weights for {-1, 0, +1} in categorical_3 mode",
    )
    parser.add_argument(
        "--calibrate-reward-logits",
        action="store_true",
        help="Apply exact Bayes logit offset -log(w) at inference for categorical_3 rewards",
    )
    parser.add_argument(
        "--amp-mode",
        type=str,
        default="auto",
        choices=["auto", "bf16", "fp16", "off"],
        help="Mixed-precision mode (auto uses bf16 when supported, fp16+GradScaler on Turing GPUs)",
    )
    parser.add_argument(
        "--p-ss-max",
        type=float,
        default=0.70,
        help="Scheduled sampling probability in the final k_roll=16 curriculum stage",
    )
    parser.add_argument(
        "--extra-replay",
        type=str,
        default="",
        help="Optional exploratory replay_explore.npz mixed into training batches only (keeps val_buf comparable)",
    )
    parser.add_argument(
        "--extra-prob",
        type=float,
        default=0.25,
        help="Probability of drawing a training batch from --extra-replay when provided",
    )
    parser.add_argument(
        "--reward-mode", type=str, default="categorical_3", choices=["categorical_3", "symlog_twohot"]
    )
    parser.add_argument(
        "--data-fraction", type=float, default=1.0, help="Fraction of replay transitions to use (Exp 4)"
    )
    parser.add_argument(
        "--diagnostic-horizon", type=int, default=40, help="Horizon K for rollout GIF & MSE diagnostics"
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(out_dir, vars(args))
    logger = JSONLLogger(out_dir / "metrics.jsonl")

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    full_buf = AtariReplayBuffer.load(args.replay)
    split_idx = max(60, int(0.95 * len(full_buf)))
    val_len = max(1, len(full_buf) - split_idx)
    val_buf = AtariReplayBuffer(capacity=max(60, val_len))
    val_buf.frames[:val_len] = full_buf.frames[split_idx : len(full_buf)]
    val_buf.actions[:val_len] = full_buf.actions[split_idx : len(full_buf)]
    val_buf.rewards[:val_len] = full_buf.rewards[split_idx : len(full_buf)]
    val_buf.raw_rewards[:val_len] = full_buf.raw_rewards[split_idx : len(full_buf)]
    val_buf.dones[:val_len] = full_buf.dones[split_idx : len(full_buf)]
    val_buf.ep_starts[:val_len] = full_buf.ep_starts[split_idx : len(full_buf)]
    val_buf.ep_starts[0] = True
    val_buf.terminal_next_frames = {
        idx - split_idx: frm
        for idx, frm in full_buf.terminal_next_frames.items()
        if split_idx <= idx < len(full_buf)
    }
    val_buf.size = val_len

    train_n = max(60, int(split_idx * args.data_fraction))
    train_buf = AtariReplayBuffer(capacity=train_n)
    train_buf.frames[:train_n] = full_buf.frames[:train_n]
    train_buf.actions[:train_n] = full_buf.actions[:train_n]
    train_buf.rewards[:train_n] = full_buf.rewards[:train_n]
    train_buf.raw_rewards[:train_n] = full_buf.raw_rewards[:train_n]
    train_buf.dones[:train_n] = full_buf.dones[:train_n]
    train_buf.ep_starts[:train_n] = full_buf.ep_starts[:train_n]
    train_buf.terminal_next_frames = {
        idx: frm for idx, frm in full_buf.terminal_next_frames.items() if idx < train_n
    }
    train_buf.size = train_n

    extra_buf = None
    if args.extra_replay and Path(args.extra_replay).exists():
        extra_buf = AtariReplayBuffer.load(args.extra_replay)
        print(f"Loaded extra exploratory replay ({len(extra_buf)} transitions) from {args.extra_replay} (p={args.extra_prob})")

    rw_parts = [float(x.strip()) for x in args.reward_class_weights.split(",")]
    if len(rw_parts) != 3:
        parser.error("--reward-class-weights must have exactly 3 comma-separated floats")

    use_v2 = args.arch_version == "v2"
    logit_offset = None
    if args.calibrate_reward_logits and args.reward_mode == "categorical_3":
        logit_offset = tuple(float(np.log(max(w, 1e-6))) for w in rw_parts)

    model = AtariWorldModel(
        num_actions=18,
        base_channels=args.base_channels,
        reward_mode=args.reward_mode,
        name=args.name,
        use_coord_conv=use_v2,
        use_bottleneck_attn=use_v2,
        multiscale_reward_head=use_v2,
        reward_logit_offset=logit_offset,
    )
    trainer = WorldModelTrainer(
        model=model,
        lr=args.lr,
        motion_weight=args.motion_weight,
        foreground_weight=args.foreground_weight,
        static_clip=args.static_clip,
        smooth_l1_beta=args.smooth_l1_beta,
        bptt_chunk=args.bptt_chunk,
        reward_class_weights=(rw_parts[0], rw_parts[1], rw_parts[2]),
        total_steps=args.total_steps,
        amp_mode=args.amp_mode,
        device=args.device,
    )
    print(
        f"World model {args.name}: arch={args.arch_version}, amp={trainer.amp_label}, "
        f"motion_w={args.motion_weight}, fg_w={args.foreground_weight}, "
        f"static_clip={args.static_clip}, beta={args.smooth_l1_beta}, "
        f"bptt_chunk={args.bptt_chunk}, logit_offset={logit_offset}"
    )

    use_raw = args.reward_mode == "symlog_twohot"
    k_diag = min(args.diagnostic_horizon, max(1, len(val_buf) - 5))
    val_s0, val_act, val_rew, val_tgt, _ = val_buf.sample_sequences(
        batch_size=8, seq_len=k_diag, rng=rng, use_raw_rewards=use_raw
    )

    mid_step = max(1, args.total_steps // 2)
    pbar = tqdm(range(1, args.total_steps + 1), desc=f"WM {args.name} (frac={args.data_fraction})")
    loss_log = []
    for step in pbar:
        frac = step / args.total_steps
        if frac <= 0.25:
            k_roll, p_ss = 1, 0.0
        elif frac <= 0.50:
            k_roll, p_ss = 4, min(0.30, args.p_ss_max)
        elif frac <= 0.75:
            k_roll, p_ss = 8, min(0.55, args.p_ss_max)
        else:
            k_roll, p_ss = 16, args.p_ss_max

        use_extra = extra_buf is not None and (rng.random() < args.extra_prob)
        src_buf = extra_buf if use_extra else train_buf
        k_roll = min(k_roll, max(1, len(src_buf) - 2))
        metrics = trainer.train_step_from_buffer(
            src_buf, batch_size=args.batch_size, rollout_k=k_roll, p_scheduled_sampling=p_ss, rng=rng
        )
        if step % args.log_every == 0 or step == args.total_steps:
            rec = {"step": step, "k_roll": k_roll, "p_ss": p_ss, **metrics}
            loss_log.append(rec)
            logger.log({"type": "train", **rec})
            pbar.set_postfix({"loss": f"{metrics['loss']:.4f}", "frame": f"{metrics['frame_loss']:.4f}"})

        if step == mid_step and args.total_steps >= 2:
            mid_diag = trainer.evaluate_rollout_diagnostics(val_s0, val_act, val_rew, val_tgt)
            logger.log({"type": "val", "step": step, **_psnr_summary(mid_diag)})
            trainer.save_rollout_gif(val_s0, val_act, val_tgt, out_dir / f"rollout_diag_mid_K{k_diag}.gif")

    model.save(
        out_dir / "world_model.pt",
        extra={"data_fraction": args.data_fraction, "train_steps": args.total_steps},
    )

    diag = trainer.evaluate_rollout_diagnostics(val_s0, val_act, val_rew, val_tgt)
    summary = _psnr_summary(diag)
    logger.log({"type": "val", "step": args.total_steps, **summary})
    trainer.save_rollout_gif(val_s0, val_act, val_tgt, out_dir / f"rollout_diag_K{k_diag}.gif")
    (out_dir / "train_log.json").write_text(json.dumps(loss_log, indent=2), encoding="utf-8")
    (out_dir / "val_diagnostics.json").write_text(
        json.dumps({"summary": summary, **diag}, indent=2), encoding="utf-8"
    )
    print(
        f"Saved world model to {out_dir / 'world_model.pt'} | "
        f"Step-1 PSNR={summary['psnr_step1']:.2f} dB, Step-{k_diag} PSNR={summary['psnr_step_last']:.2f} dB"
    )


if __name__ == "__main__":
    main()
