"""Fitted Q-Evaluation (FQE) to construct adversarial Q_Bad_Consistent distractors."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from n_to_1.agents.dqn import AtariReplayBuffer, NatureQNetwork


class FittedQEvaluator:
    """Trains a Q-network that accurately evaluates a fixed weak policy pi_bad
    while ensuring argmax_a Q(s, a) == pi_bad(s) via a margin penalty.

    Resulting Q_Bad_Consistent has near-zero Bellman error under its own greedy
    rollouts yet induces a terrible policy, exposing pure value-error selection.
    """

    def __init__(
        self,
        num_actions: int = 18,
        gamma: float = 0.99,
        lr: float = 1e-4,
        margin: float = 0.5,
        margin_weight: float = 0.5,
        target_sync_freq: int = 500,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_actions = num_actions
        self.gamma = gamma
        self.margin = margin
        self.margin_weight = margin_weight
        self.target_sync_freq = target_sync_freq
        self.device = torch.device(device)

        self.q_net = NatureQNetwork(4, num_actions).to(self.device)
        self.target_net = NatureQNetwork(4, num_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr, eps=1.5e-4)
        self.steps = 0

    def train_on_buffer(
        self,
        buffer: AtariReplayBuffer,
        policy_fn: Callable[[torch.Tensor], torch.Tensor],
        num_steps: int = 5000,
        batch_size: int = 32,
        seed: int = 0,
    ) -> dict[str, float]:
        """Run FQE updates on transitions collected under (or evaluated on) pi_bad."""
        rng = np.random.default_rng(seed)
        losses = []
        td_losses = []
        for _ in range(num_steps):
            s, a, r, s_next, done = buffer.sample(batch_size, rng=rng)
            s_t = torch.as_tensor(s, device=self.device)
            a_t = torch.as_tensor(a, dtype=torch.long, device=self.device)
            r_t = torch.as_tensor(r, dtype=torch.float32, device=self.device)
            sn_t = torch.as_tensor(s_next, device=self.device)
            d_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                pi_next = policy_fn(sn_t).long()
                q_next = self.target_net(sn_t).gather(1, pi_next.unsqueeze(1)).squeeze(1)
                target = r_t + self.gamma * (1.0 - d_t) * q_next
                pi_curr = policy_fn(s_t).long()

            self.q_net.train()
            q_all = self.q_net(s_t)
            q_sa = q_all.gather(1, a_t.unsqueeze(1)).squeeze(1)
            td_loss = F.smooth_l1_loss(q_sa, target)

            # Enforce Q(s, a) <= Q(s, pi_bad(s)) - margin for a != pi_bad(s)
            q_pi = q_all.gather(1, pi_curr.unsqueeze(1))
            one_hot_pi = F.one_hot(pi_curr, num_classes=self.num_actions).bool()
            violations = F.relu(q_all - q_pi + self.margin)
            violations = violations.masked_fill(one_hot_pi, 0.0)
            margin_loss = violations.mean()

            loss = td_loss + self.margin_weight * margin_loss
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
            self.optimizer.step()

            self.steps += 1
            if self.steps % self.target_sync_freq == 0:
                self.target_net.load_state_dict(self.q_net.state_dict())

            losses.append(float(loss.item()))
            td_losses.append(float(td_loss.item()))

        self.q_net.eval()
        return {
            "mean_loss": float(np.mean(losses)),
            "mean_td_loss": float(np.mean(td_losses)),
            "final_td_loss": float(np.mean(td_losses[-min(50, len(td_losses)) :])),
        }
