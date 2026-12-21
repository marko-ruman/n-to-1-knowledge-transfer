"""SimPLe-inspired Residual U-Net Atari World Model H_i with FiLM action conditioning."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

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


class BottleneckSelfAttention(nn.Module):
    """Lightweight multi-head self-attention at the spatial bottleneck with zero-init residual."""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, channels)
        while channels % g != 0 and g > 1:
            g -= 1
        self.num_heads = num_heads if (channels % num_heads == 0) else 1
        self.head_dim = channels // self.num_heads
        self.norm = nn.GroupNorm(g, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        n = h * w
        qkv = self.qkv(self.norm(x))
        qkv = qkv.reshape(b, 3, self.num_heads, self.head_dim, n).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, heads, H*W, head_dim]
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.permute(0, 1, 3, 2).reshape(b, c, h, w)
        return x + self.proj(out)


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
        use_coord_conv: bool = False,
        use_bottleneck_attn: bool = False,
        multiscale_reward_head: bool = False,
        reward_logit_offset: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.base_channels = base_channels
        self.cond_dim = cond_dim
        self.reward_mode = reward_mode
        self.name = name
        self.use_coord_conv = bool(use_coord_conv)
        self.use_bottleneck_attn = bool(use_bottleneck_attn)
        self.multiscale_reward_head = bool(multiscale_reward_head)
        self.reward_logit_offset: tuple[float, ...] | None = (
            tuple(float(v) for v in reward_logit_offset) if reward_logit_offset is not None else None
        )

        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 6

        self.act_embed = nn.Sequential(
            nn.Embedding(num_actions, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Encoder: 84 -> 42 -> 21 -> 11
        in_ch = 6 if self.use_coord_conv else 4
        self.enc_in = nn.Conv2d(in_ch, c1, kernel_size=3, padding=1)
        if self.use_coord_conv:
            ys = torch.linspace(-1.0, 1.0, 84)
            xs = torch.linspace(-1.0, 1.0, 84)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("coord_grid", torch.stack([yy, xx], dim=0).unsqueeze(0))
        self.enc1 = FiLMResBlock(c1, cond_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1)  # 84 -> 42
        self.enc2 = FiLMResBlock(c2, cond_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1)  # 42 -> 21
        self.enc3 = FiLMResBlock(c3, cond_dim)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1)  # 21 -> 11

        # Bottleneck
        self.mid1 = FiLMResBlock(c4, cond_dim)
        self.mid_attn = BottleneckSelfAttention(c4, num_heads=4) if self.use_bottleneck_attn else None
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

        if self.multiscale_reward_head:
            head_in = 2 * (c4 + c2 + c1) + 3 + cond_dim
            rew_hidden, done_hidden = 192, 96
        else:
            head_in = c4 * 2 + cond_dim
            rew_hidden, done_hidden = 128, 64

        if reward_mode == "categorical_3":
            self.reward_head = nn.Sequential(
                nn.Linear(head_in, rew_hidden),
                nn.SiLU(),
                nn.Linear(rew_hidden, 3),  # logits for {-1, 0, +1}
            )
            self.register_buffer("symlog_bins", torch.empty(0))
        elif reward_mode == "symlog_twohot":
            self.reward_head = nn.Sequential(
                nn.Linear(head_in, rew_hidden),
                nn.SiLU(),
                nn.Linear(rew_hidden, num_symlog_bins),
            )
            self.register_buffer("symlog_bins", torch.linspace(-symlog_range, symlog_range, num_symlog_bins))
        else:
            raise ValueError(f"Unsupported reward_mode: {reward_mode}")

        self.done_head = nn.Sequential(
            nn.Linear(head_in, done_hidden),
            nn.SiLU(),
            nn.Linear(done_hidden, 1),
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

        enc_x = s
        if self.use_coord_conv:
            grid = self.coord_grid.to(device=s.device, dtype=s.dtype)
            if s.shape[2:] != grid.shape[2:]:
                grid = F.interpolate(grid, size=s.shape[2:], mode="bilinear", align_corners=True)
            enc_x = torch.cat([s, grid.expand(s.shape[0], -1, -1, -1)], dim=1)

        h1 = self.enc1(self.enc_in(enc_x), cond)
        h2 = self.enc2(self.down1(h1), cond)
        h3 = self.enc3(self.down2(h2), cond)
        z = self.down3(h3)
        z = self.mid1(z, cond)
        if self.mid_attn is not None:
            z = self.mid_attn(z)
        z = self.mid2(z, cond)

        # U-Net decoder
        u3 = F.interpolate(z, size=h3.shape[2:], mode="nearest")
        u3 = self.dec3(self.dec3_proj(torch.cat([u3, h3], dim=1)), cond)

        u2 = F.interpolate(u3, size=h2.shape[2:], mode="nearest")
        u2 = self.dec2(self.dec2_proj(torch.cat([u2, h2], dim=1)), cond)

        u1 = F.interpolate(u2, size=h1.shape[2:], mode="nearest")
        u1 = self.dec1(self.dec1_proj(torch.cat([u1, h1], dim=1)), cond)

        delta_f = self.frame_head(u1)
        next_frame = s[:, -1:] + delta_f

        # Predict reward & done
        z_avg = z.mean(dim=(2, 3))
        z_max = z.amax(dim=(2, 3))
        if self.multiscale_reward_head:
            u2_avg = u2.mean(dim=(2, 3))
            u2_max = u2.amax(dim=(2, 3))
            u1_avg = u1.mean(dim=(2, 3))
            u1_max = u1.amax(dim=(2, 3))
            delta_abs = delta_f.abs()
            delta_stats = torch.cat(
                [delta_abs.mean(dim=(2, 3)), delta_abs.amax(dim=(2, 3)), delta_f.mean(dim=(2, 3))],
                dim=1,
            )
            feat = torch.cat([z_avg, z_max, u2_avg, u2_max, u1_avg, u1_max, delta_stats, cond], dim=1)
        else:
            feat = torch.cat([z_avg, z_max, cond], dim=1)

        reward_logits = self.reward_head(feat)
        done_logit = self.done_head(feat).squeeze(1)

        if clamp_output:
            next_frame = torch.clamp(next_frame, 0.0, 1.0)
        return next_frame, reward_logits, done_logit

    def expected_reward_from_logits(self, reward_logits: torch.Tensor) -> torch.Tensor:
        logits_f = reward_logits.float()
        if self.reward_mode == "categorical_3" and self.reward_logit_offset is not None:
            offset = torch.tensor(self.reward_logit_offset, device=logits_f.device, dtype=logits_f.dtype)
            logits_f = logits_f - offset
        probs = F.softmax(logits_f, dim=-1)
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
                    "use_coord_conv": self.use_coord_conv,
                    "use_bottleneck_attn": self.use_bottleneck_attn,
                    "multiscale_reward_head": self.multiscale_reward_head,
                    "reward_logit_offset": list(self.reward_logit_offset)
                    if self.reward_logit_offset is not None
                    else None,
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
