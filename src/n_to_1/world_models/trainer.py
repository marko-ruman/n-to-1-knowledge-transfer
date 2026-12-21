"""Multi-step scheduled-sampling trainer and rollout diagnostics for AtariWorldModel."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Literal, Sequence

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from n_to_1.agents.dqn import AtariReplayBuffer
from n_to_1.types import Transition
from n_to_1.world_models.unet_world_model import AtariWorldModel, symlog, twohot_encode


class WorldModelTrainer:
    """Trains AtariWorldModel with motion-weighted focal loss & multi-step scheduled sampling."""

    def __init__(
        self,
        model: AtariWorldModel,
        lr: float = 3e-4,
        motion_weight: float = 8.0,
        static_clip: float = 0.005,
        reward_loss_weight: float = 0.25,
        done_loss_weight: float = 0.25,
        done_pos_weight: float = 10.0,
        reward_class_weights: tuple[float, float, float] = (2.5, 0.5, 2.5),
        foreground_weight: float = 0.0,
        smooth_l1_beta: float = 0.02,
        bptt_chunk: int = 1,
        grad_clip: float = 1.0,
        total_steps: int | None = None,
        use_bf16: bool = True,
        amp_mode: Literal["auto", "bf16", "fp16", "off"] = "auto",
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.device = torch.device(device)
        self.motion_weight = motion_weight
        self.foreground_weight = float(foreground_weight)
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.bptt_chunk = max(1, int(bptt_chunk))
        self.static_clip = static_clip
        self.reward_loss_weight = reward_loss_weight
        self.done_loss_weight = done_loss_weight
        self.done_pos_weight = done_pos_weight
        self.reward_class_weights = tuple(float(w) for w in reward_class_weights)
        self.grad_clip = grad_clip

        if self.device.type != "cuda" or not use_bf16 or amp_mode == "off":
            self.amp_dtype: torch.dtype | None = None
            self.use_amp = False
            self.scaler: torch.amp.GradScaler | None = None
            self.amp_label = "fp32"
        elif amp_mode == "bf16" or (
            amp_mode == "auto"
            and torch.cuda.get_device_capability(self.device)[0] >= 8
            and torch.cuda.is_bf16_supported()
        ):
            self.amp_dtype = torch.bfloat16
            self.use_amp = True
            self.scaler = None
            self.amp_label = "bf16"
        else:
            self.amp_dtype = torch.float16
            self.use_amp = True
            self.scaler = torch.amp.GradScaler("cuda", enabled=True)
            self.amp_label = "fp16+GradScaler"
        self.use_bf16 = self.amp_dtype == torch.bfloat16
        # eps=1e-5 prevents AdamW from amplifying rare reward spikes when frame_loss is tiny
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4, eps=1e-5)
        self.scheduler = None
        if total_steps is not None and total_steps > 0:
            warmup = min(1000, max(1, total_steps // 20))
            def _lr_lambda(step_idx: int) -> float:
                if step_idx < warmup:
                    return float(step_idx + 1) / float(warmup)
                prog = float(step_idx - warmup) / float(max(1, total_steps - warmup))
                return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, _lr_lambda)
        self.steps = 0

    def _reward_loss(self, logits: torch.Tensor, target_r: torch.Tensor) -> torch.Tensor:
        if self.model.reward_mode == "categorical_3":
            # Map {-1, 0, +1} -> {0, 1, 2}
            cls = torch.clamp(torch.round(target_r), -1, 1).long() + 1
            weights = torch.tensor(self.reward_class_weights, device=logits.device, dtype=torch.float32)
            return F.cross_entropy(logits.float(), cls, weight=weights)
        bins = self.model.symlog_bins.to(logits.device)
        probs = twohot_encode(symlog(target_r.float()), bins)
        log_p = F.log_softmax(logits.float(), dim=-1)
        return -(probs * log_p).sum(dim=-1).mean()

    def compute_sequence_loss(
        self,
        s0: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        target_frames: torch.Tensor,
        dones: torch.Tensor,
        p_scheduled_sampling: float = 0.0,
        do_backward: bool = False,
        use_amp: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Unroll K steps with scheduled sampling; optionally backward per step to keep VRAM < 1 GB."""
        B, K = actions.shape
        curr_s = s0.float() / 255.0 if s0.dtype == torch.uint8 else s0.float()
        gt_frames_f = target_frames.float() / 255.0 if target_frames.dtype == torch.uint8 else target_frames.float()
        prev_gt_f = curr_s[:, -1:].clone()

        total_frame_loss = 0.0
        total_rew_loss = 0.0
        total_done_loss = 0.0
        total_loss_accum = torch.zeros((), device=self.device) if not do_backward else None
        chunk_loss: torch.Tensor | None = None
        chunk_size = max(1, int(self.bptt_chunk))

        pos_w = torch.tensor([self.done_pos_weight], device=self.device, dtype=torch.float32)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=self.amp_dtype)
            if (use_amp and self.amp_dtype is not None)
            else nullcontext()
        )

        for t in range(K):
            a_t = actions[:, t]
            gt_f = gt_frames_f[:, t : t + 1]
            gt_r = rewards[:, t]
            gt_d = dones[:, t].float()

            with amp_ctx:
                pred_f, rew_logits, done_logit = self.model(curr_s, a_t, clamp_output=False)

                # Motion + optional local-contrast sprite-weighted pixel loss
                motion = ((gt_f - prev_gt_f).abs() > 0.015).float()
                raw_err = F.smooth_l1_loss(pred_f.float(), gt_f.float(), beta=self.smooth_l1_beta, reduction="none")
                if self.static_clip > 0.0:
                    clipped_static = torch.clamp(raw_err - self.static_clip, min=0.0)
                    pixel_err = motion * raw_err + (1.0 - motion) * clipped_static
                else:
                    pixel_err = raw_err

                if self.foreground_weight > 0.0:
                    local_contrast = (gt_f - F.avg_pool2d(gt_f, kernel_size=5, stride=1, padding=2)).abs()
                    sprite_mask = (local_contrast > 0.03).float()
                    weights = 1.0 + self.motion_weight * motion + self.foreground_weight * sprite_mask
                else:
                    weights = 1.0 + self.motion_weight * motion
                step_frame_loss = (pixel_err * weights).mean()

                step_rew_loss = self._reward_loss(rew_logits, gt_r)
                step_done_loss = F.binary_cross_entropy_with_logits(done_logit.float(), gt_d, pos_weight=pos_w)

                step_loss = (
                    step_frame_loss
                    + self.reward_loss_weight * step_rew_loss
                    + self.done_loss_weight * step_done_loss
                ) / float(K)

            is_chunk_end = ((t + 1) % chunk_size == 0) or (t + 1 == K)
            if do_backward:
                chunk_loss = step_loss if chunk_loss is None else (chunk_loss + step_loss)
                if is_chunk_end:
                    if self.scaler is not None:
                        self.scaler.scale(chunk_loss).backward()
                    else:
                        chunk_loss.backward()
                    chunk_loss = None
            else:
                total_loss_accum = total_loss_accum + step_loss

            total_frame_loss += float(step_frame_loss.detach().item())
            total_rew_loss += float(step_rew_loss.detach().item())
            total_done_loss += float(step_done_loss.detach().item())

            if t + 1 < K:
                if do_backward and is_chunk_end:
                    pred_next_frame = pred_f.detach().clamp(0.0, 1.0)
                    curr_tail = curr_s[:, 1:].detach()
                else:
                    pred_next_frame = pred_f.clamp(0.0, 1.0)
                    curr_tail = curr_s[:, 1:]
                pred_next_s = torch.cat([curr_tail, pred_next_frame], dim=1)
                gt_next_s = torch.cat([curr_tail, gt_f], dim=1)
                if p_scheduled_sampling <= 0.0:
                    curr_s = gt_next_s
                elif p_scheduled_sampling >= 1.0:
                    curr_s = pred_next_s
                else:
                    use_pred = (torch.rand(B, 1, 1, 1, device=self.device) < p_scheduled_sampling).float()
                    curr_s = use_pred * pred_next_s + (1.0 - use_pred) * gt_next_s
            prev_gt_f = gt_f

        mean_frame = total_frame_loss / float(K)
        mean_rew = total_rew_loss / float(K)
        mean_done = total_done_loss / float(K)
        mean_total = mean_frame + self.reward_loss_weight * mean_rew + self.done_loss_weight * mean_done
        metrics = {
            "loss": mean_total,
            "frame_loss": mean_frame,
            "reward_loss": mean_rew,
            "done_loss": mean_done,
        }
        out_loss = torch.tensor(mean_total, device=self.device) if do_backward else total_loss_accum
        return out_loss, metrics

    def train_step_from_buffer(
        self,
        buffer: AtariReplayBuffer,
        batch_size: int = 32,
        rollout_k: int = 1,
        p_scheduled_sampling: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        use_raw = self.model.reward_mode == "symlog_twohot"
        s0, act, rew, tgt, done = buffer.sample_sequences(
            batch_size=batch_size, seq_len=rollout_k, rng=rng, use_raw_rewards=use_raw
        )
        s0_t = torch.as_tensor(s0, device=self.device)
        act_t = torch.as_tensor(act, dtype=torch.long, device=self.device)
        rew_t = torch.as_tensor(rew, dtype=torch.float32, device=self.device)
        tgt_t = torch.as_tensor(tgt, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        _, metrics = self.compute_sequence_loss(
            s0_t,
            act_t,
            rew_t,
            tgt_t,
            done_t,
            p_scheduled_sampling=p_scheduled_sampling,
            do_backward=True,
            use_amp=self.use_amp,
        )
        if self.scaler is not None:
            if self.grad_clip > 0.0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if self.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.steps += 1
        return metrics

    def update_online(self, transitions: Sequence[Transition], grad_steps: int = 1) -> dict[str, float]:
        """Incremental 1-step online update for H_0 from recent transitions."""
        if not transitions:
            return {"loss": 0.0}
        s = torch.as_tensor(np.asarray([tr.state for tr in transitions]), device=self.device)
        a = torch.tensor([int(tr.action) for tr in transitions], dtype=torch.long, device=self.device).unsqueeze(1)
        r = torch.tensor([float(tr.reward) for tr in transitions], dtype=torch.float32, device=self.device).unsqueeze(1)
        sn = torch.as_tensor(np.asarray([tr.next_state for tr in transitions]), device=self.device)
        tgt = sn[:, -1:].contiguous()  # [B, 1, H, W]
        d = torch.tensor([1.0 if tr.done else 0.0 for tr in transitions], dtype=torch.float32, device=self.device).unsqueeze(1)

        self.model.train()
        last_metrics = {"loss": 0.0}
        for _ in range(grad_steps):
            self.optimizer.zero_grad(set_to_none=True)
            _, last_metrics = self.compute_sequence_loss(
                s, a, r, tgt, d, p_scheduled_sampling=0.0, do_backward=True, use_amp=self.use_amp
            )
            if self.scaler is not None:
                if self.grad_clip > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
            self.steps += 1
        self.model.eval()
        return last_metrics

    @torch.inference_mode()
    def evaluate_rollout_diagnostics(
        self,
        s0: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        target_frames: np.ndarray,
    ) -> dict[str, list[float]]:
        """Evaluate open-loop rollout MSE, PSNR, and reward MAE across any horizon K."""
        self.model.eval()
        B, K = actions.shape
        curr_s = torch.as_tensor(s0, device=self.device).float() / 255.0
        act_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        gt_f = torch.as_tensor(target_frames, device=self.device).float() / 255.0
        gt_r = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)

        mse_per_step: list[float] = []
        psnr_per_step: list[float] = []
        rew_mae_per_step: list[float] = []

        for t in range(K):
            curr_s, pred_r, _ = self.model.step(curr_s, act_t[:, t])
            pred_f = curr_s[:, -1]
            mse = float(F.mse_loss(pred_f, gt_f[:, t]).item())
            psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-10)))
            rmae = float(torch.abs(pred_r - gt_r[:, t]).mean().item())
            mse_per_step.append(mse)
            psnr_per_step.append(psnr)
            rew_mae_per_step.append(rmae)

        return {"mse": mse_per_step, "psnr": psnr_per_step, "reward_mae": rew_mae_per_step}

    @torch.inference_mode()
    def save_rollout_gif(
        self,
        s0: np.ndarray,
        actions: np.ndarray,
        target_frames: np.ndarray,
        save_path: str | Path,
        fps: int = 6,
    ) -> None:
        """Save side-by-side [Ground Truth | Predicted | 4x |Error|] rollout GIF."""
        self.model.eval()
        curr_s = torch.as_tensor(s0[:1], device=self.device).float() / 255.0
        act_t = torch.as_tensor(actions[:1], dtype=torch.long, device=self.device)
        gt_seq = target_frames[0]  # [K, H, W] uint8

        frames_out = []
        for t in range(actions.shape[1]):
            curr_s, _, _ = self.model.step(curr_s, act_t[:, t])
            pred_u8 = (curr_s[0, -1].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            gt_u8 = gt_seq[t]
            err_u8 = np.clip(np.abs(pred_u8.astype(np.int16) - gt_u8.astype(np.int16)) * 4, 0, 255).astype(np.uint8)
            panel = np.concatenate([gt_u8, pred_u8, err_u8], axis=1)
            # Upscale 2x nearest-neighbor for crisp viewing
            panel = np.repeat(np.repeat(panel, 2, axis=0), 2, axis=1)
            frames_out.append(panel)

        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(p, frames_out, duration=1000.0 / max(fps, 1), loop=0)
