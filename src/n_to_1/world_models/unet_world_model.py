"""SimPLe-inspired Residual U-Net Atari World Model H_i with FiLM action conditioning."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


def twohot_encode(target_symlog: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Encode scalar tensor [B] into two-hot probability distribution over `bins` [K]."""
    k = bins.numel()
    clamped = torch.clamp(target_symlog, min=bins[0], max=bins[-1])
    idx_hi = torch.searchsorted(bins, clamped, right=False).clamp(1, k - 1)
    idx_lo = idx_hi - 1
    b_lo = bins[idx_lo]
    b_hi = bins[idx_hi]
    denom = (b_hi - b_lo).clamp(min=1e-6)
    w_hi = (clamped - b_lo) / denom
    w_lo = 1.0 - w_hi

    probs = torch.zeros(target_symlog.shape[0], k, device=target_symlog.device, dtype=torch.float32)
    probs.scatter_add_(1, idx_lo.unsqueeze(1), w_lo.unsqueeze(1))
    probs.scatter_add_(1, idx_hi.unsqueeze(1), w_hi.unsqueeze(1))
    return probs


class FiLMResBlock(nn.Module):
    """Residual block with GroupNorm, SiLU, and optional FiLM action modulation."""

    def __init__(self, channels: int, cond_dim: int | None = None, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, channels)
        while channels % g != 0 and g > 1:
            g -= 1
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.film = nn.Linear(cond_dim, 2 * channels) if cond_dim is not None else None

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.norm2(h)
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=1)
            h = h * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        h = self.conv2(F.silu(h))
        return x + h


class AtariWorldModel(nn.Module):
    """Action-conditional Residual U-Net predicting next frame, reward, and done."""

    def __init__(
        self,
        num_actions: int = 18,
        base_channels: int = 32,
        cond_dim: int = 128,
        reward_mode: Literal["categorical_3", "symlog_twohot"] = "categorical_3",
        num_symlog_bins: int = 41,
        symlog_range: float = 10.0,
        name: str = "H",
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.base_channels = base_channels
        self.cond_dim = cond_dim
        self.reward_mode = reward_mode
        self.name = name

        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6

        self.act_embed = nn.Sequential(
            nn.Embedding(num_actions, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Encoder: 84 -> 42 -> 21 -> 11
        self.enc_in = nn.Conv2d(4, c1, kernel_size=3, padding=1)
        self.enc1 = FiLMResBlock(c1, cond_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)  # 84 -> 42
        self.enc2 = FiLMResBlock(c2, cond_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)  # 42 -> 21
        self.enc3 = FiLMResBlock(c3, cond_dim)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1)  # 21 -> 11

        # Bottleneck
        self.mid1 = FiLMResBlock(c4, cond_dim)
        self.mid2 = FiLMResBlock(c4, cond_dim)

        # Decoder: 11 -> 21 -> 42 -> 84
        self.dec3_proj = nn.Conv2d(c4 + c3, c3, kernel_size=3, padding=1)
        self.dec3 = FiLMResBlock(c3, cond_dim)
        self.dec2_proj = nn.Conv2d(c3 + c2, c2, kernel_size=3, padding=1)
        self.dec2 = FiLMResBlock(c2, cond_dim)
        self.dec1_proj = nn.Conv2d(c2 + c1, c1, kernel_size=3, padding=1)
        self.dec1 = FiLMResBlock(c1, cond_dim)

        self.frame_head = nn.Conv2d(c1, 1, kernel_size=3, padding=1)
        # Start near identity (delta_f = 0) to avoid early saturation/spikes
        nn.init.zeros_(self.frame_head.weight)
        nn.init.zeros_(self.frame_head.bias)

        head_in = c4 * 2 + cond_dim
        if reward_mode == "categorical_3":
            self.reward_head = nn.Sequential(
                nn.Linear(head_in, 128),
                nn.SiLU(),
                nn.Linear(128, 3),  # logits for {-1, 0, +1}
            )
            self.register_buffer("symlog_bins", torch.empty(0))
        elif reward_mode == "symlog_twohot":
            self.reward_head = nn.Sequential(
                nn.Linear(head_in, 128),
                nn.SiLU(),
                nn.Linear(128, num_symlog_bins),
            )
            self.register_buffer("symlog_bins", torch.linspace(-symlog_range, symlog_range, num_symlog_bins))
        else:
            raise ValueError(f"Unsupported reward_mode: {reward_mode}")

        self.done_head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def _normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        if state.dtype == torch.uint8:
            return state.float().div_(255.0)
        return state.float()

    def forward(
        self, state: torch.Tensor, action: torch.Tensor, clamp_output: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pred_next_frame [B,1,84,84], reward_logits [B,K], done_logit [B])."""
        s = self._normalize_state(state)
        cond = self.act_embed(action.long())

        h1 = self.enc1(self.enc_in(s), cond)
        h2 = self.enc2(self.down1(h1), cond)
        h3 = self.enc3(self.down2(h2), cond)
        z = self.down3(h3)
        z = self.mid2(self.mid1(z, cond), cond)

        # Predict reward & done from pooled bottleneck + action embedding
        z_avg = z.mean(dim=(2, 3))
        z_max = z.amax(dim=(2, 3))
        feat = torch.cat([z_avg, z_max, cond], dim=1)
        reward_logits = self.reward_head(feat)
        done_logit = self.done_head(feat).squeeze(1)

        # U-Net decoder
        u3 = F.interpolate(z, size=h3.shape[2:], mode="nearest")
        u3 = self.dec3(self.dec3_proj(torch.cat([u3, h3], dim=1)), cond)

        u2 = F.interpolate(u3, size=h2.shape[2:], mode="nearest")
        u2 = self.dec2(self.dec2_proj(torch.cat([u2, h2], dim=1)), cond)

        u1 = F.interpolate(u2, size=h1.shape[2:], mode="nearest")
        u1 = self.dec1(self.dec1_proj(torch.cat([u1, h1], dim=1)), cond)

        delta_f = self.frame_head(u1)
        next_frame = s[:, -1:] + delta_f
        if clamp_output:
            next_frame = torch.clamp(next_frame, 0.0, 1.0)
        return next_frame, reward_logits, done_logit

    def expected_reward_from_logits(self, reward_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(reward_logits.float(), dim=-1)
        if self.reward_mode == "categorical_3":
            values = torch.tensor([-1.0, 0.0, 1.0], device=probs.device, dtype=probs.dtype)
            return (probs * values).sum(dim=-1)
        bins = self.symlog_bins.to(probs.device, dtype=probs.dtype)
        return symexp((probs * bins).sum(dim=-1))

    def step(self, state: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one rollout step: returns (next_state [B,4,84,84], pred_reward [B], pred_done_prob [B])."""
        s = self._normalize_state(state)
        next_frame, rew_logits, done_logit = self.forward(s, action)
        next_state = torch.cat([s[:, 1:], next_frame], dim=1)
        pred_reward = self.expected_reward_from_logits(rew_logits)
        pred_done = torch.sigmoid(done_logit.float())
        return next_state, pred_reward, pred_done

    def predict_one_step_errors(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_state: torch.Tensor,
        done: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return decoupled per-sample 1-step errors (eps_s [RMSE], eps_r [L1], eps_d [L1])."""
        sn = self._normalize_state(next_state)
        gt_frame = sn[:, -1:]
        pred_frame, rew_logits, done_logit = self.forward(state, action)
        pred_r = self.expected_reward_from_logits(rew_logits)
        pred_d = torch.sigmoid(done_logit.float())

        mse_pixel = F.mse_loss(pred_frame.float(), gt_frame.float(), reduction="none").mean(dim=(1, 2, 3))
        eps_s = torch.sqrt(mse_pixel + 1e-8)
        eps_r = torch.abs(reward.float() - pred_r)
        eps_d = torch.abs(done.float() - pred_d)
        return eps_s, eps_r, eps_d

    def save(self, path: str | Path, extra: dict | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "config": {
                    "num_actions": self.num_actions,
                    "base_channels": self.base_channels,
                    "cond_dim": self.cond_dim,
                    "reward_mode": self.reward_mode,
                    "name": self.name,
                },
                "extra": extra or {},
            },
            p,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "AtariWorldModel":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt["config"]
        model = cls(**cfg).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model
