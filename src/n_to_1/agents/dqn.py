"""Nature CNN Double-DQN agent and sequence-capable Atari replay buffer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NatureQNetwork(nn.Module):
    """Mnih et al. (2015) CNN Q-network with optional Dueling head."""

    def __init__(self, in_channels: int = 4, num_actions: int = 18, dueling: bool = False) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_actions = num_actions
        self.dueling = dueling

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        # For 84x84 input: 84 -> 20 -> 9 -> 7, so 64 * 7 * 7 = 3136
        if dueling:
            self.val_head = nn.Sequential(nn.Linear(3136, 512), nn.ReLU(inplace=True), nn.Linear(512, 1))
            self.adv_head = nn.Sequential(
                nn.Linear(3136, 512), nn.ReLU(inplace=True), nn.Linear(512, num_actions)
            )
        else:
            self.fc = nn.Sequential(
                nn.Linear(3136, 512),
                nn.ReLU(inplace=True),
                nn.Linear(512, num_actions),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        feats = self.conv(x).flatten(1)
        if self.dueling:
            v = self.val_head(feats)
            a = self.adv_head(feats)
            return v + (a - a.mean(dim=1, keepdim=True))
        return self.fc(feats)

    @torch.no_grad()
    def act(self, state: np.ndarray, epsilon: float = 0.0, rng: np.random.Generator | None = None) -> int:
        if epsilon > 0.0:
            r = rng.random() if rng is not None else np.random.random()
            if r < epsilon:
                if rng is not None:
                    return int(rng.integers(self.num_actions))
                return int(np.random.randint(self.num_actions))
        device = next(self.parameters()).device
        t = torch.as_tensor(state, device=device).unsqueeze(0)
        q = self.forward(t)
        return int(q.argmax(dim=1).item())


class AtariReplayBuffer:
    """Memory-efficient uint8 frame buffer supporting both DQN batches and K-step WM sequences."""

    def __init__(self, capacity: int = 250_000, frame_shape: tuple[int, int] = (84, 84), stack_size: int = 4) -> None:
        self.capacity = int(capacity)
        self.frame_shape = frame_shape
        self.stack_size = stack_size

        self.frames = np.zeros((self.capacity, *frame_shape), dtype=np.uint8)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.raw_rewards = np.zeros(self.capacity, dtype=np.float32)
        self.dones = np.zeros(self.capacity, dtype=bool)
        self.ep_starts = np.zeros(self.capacity, dtype=bool)
        self.terminal_next_frames: dict[int, np.ndarray] = {}

        self.ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        raw_reward: float | None = None,
        ep_start: bool = False,
    ) -> None:
        """Push a single transition where obs/next_obs have shape [stack_size, H, W] uint8."""
        idx = self.ptr
        self.frames[idx] = obs[-1]
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.raw_rewards[idx] = float(reward if raw_reward is None else raw_reward)
        self.dones[idx] = bool(done)
        self.ep_starts[idx] = bool(ep_start)

        if done:
            self.terminal_next_frames[idx] = next_obs[-1].copy()
        else:
            self.terminal_next_frames.pop(idx, None)

        # If overwriting an old entry, ensure next slot is marked ep_start if needed
        next_idx = (idx + 1) % self.capacity
        if self.size == self.capacity:
            self.ep_starts[next_idx] = True

        self.ptr = next_idx
        self.size = min(self.size + 1, self.capacity)

    def _get_stack(self, idx: int) -> np.ndarray:
        """Reconstruct 4-frame stack ending at `idx`, clamping at episode start."""
        stack = np.empty((self.stack_size, *self.frame_shape), dtype=np.uint8)
        cur = idx
        hit_start = False
        for k in range(self.stack_size - 1, -1, -1):
            stack[k] = self.frames[cur]
            if hit_start or self.ep_starts[cur] or (cur == 0 and self.size < self.capacity):
                hit_start = True
                # Fill remaining earlier slots with the same earliest frame
                for m in range(k - 1, -1, -1):
                    stack[m] = self.frames[cur]
                break
            prev = (cur - 1) % self.capacity
            if self.dones[prev]:
                hit_start = True
                for m in range(k - 1, -1, -1):
                    stack[m] = self.frames[cur]
                break
            cur = prev
        return stack

    def _get_next_stack(self, idx: int, curr_stack: np.ndarray) -> np.ndarray:
        if self.dones[idx]:
            nf = self.terminal_next_frames.get(idx, curr_stack[-1])
        else:
            nxt = (idx + 1) % self.capacity
            nf = self.frames[nxt]
        out = np.empty_like(curr_stack)
        out[:-1] = curr_stack[1:]
        out[-1] = nf
        return out

    def sample(
        self, batch_size: int, rng: np.random.Generator | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample random transition batch (s, a, r, s_next, done) for DQN."""
        if self.size < 2:
            raise ValueError("Replay buffer needs at least 2 transitions to sample")
        max_idx = self.size - 1 if self.size < self.capacity else self.capacity
        # Avoid sampling the most recent incomplete slot (self.ptr - 1) if not done
        r_gen = rng if rng is not None else np.random.default_rng()
        valid_hi = self.size - 1 if self.size < self.capacity else self.capacity
        idxs = r_gen.integers(0, valid_hi, size=batch_size)
        if self.size == self.capacity:
            bad = idxs == ((self.ptr - 1) % self.capacity)
            while np.any(bad):
                idxs[bad] = r_gen.integers(0, valid_hi, size=int(np.sum(bad)))
                bad = (idxs == ((self.ptr - 1) % self.capacity)) & (~self.dones[idxs])

        s = np.stack([self._get_stack(int(i)) for i in idxs], axis=0)
        s_next = np.stack([self._get_next_stack(int(i), s[k]) for k, i in enumerate(idxs)], axis=0)
        return (
            s,
            self.actions[idxs].copy(),
            self.rewards[idxs].copy(),
            s_next,
            self.dones[idxs].copy(),
        )

    def sample_n_step(
        self,
        batch_size: int,
        n_step: int = 3,
        gamma: float = 0.99,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample n-step transitions (s, a, r_n, s_next_n, done_n, gamma_n)."""
        if n_step <= 1:
            s, a, r, sn, d = self.sample(batch_size, rng=rng)
            return s, a, r, sn, d, np.full(batch_size, gamma, dtype=np.float32)

        if self.size < n_step + 1:
            raise ValueError(f"Replay buffer size {self.size} too small for n_step={n_step}")
        r_gen = rng if rng is not None else np.random.default_rng()

        if self.size < self.capacity:
            valid_hi = self.size - n_step
            idxs = r_gen.integers(0, valid_hi, size=batch_size)
        else:
            cap = self.capacity
            idxs = r_gen.integers(0, cap, size=batch_size)
            bad = ((idxs - self.ptr) % cap < self.stack_size) | (((self.ptr - 1 - idxs) % cap) < n_step)
            while np.any(bad):
                idxs[bad] = r_gen.integers(0, cap, size=int(np.sum(bad)))
                bad = ((idxs - self.ptr) % cap < self.stack_size) | (((self.ptr - 1 - idxs) % cap) < n_step)

        s_list = []
        sn_list = []
        act_out = np.empty(batch_size, dtype=np.int64)
        rew_out = np.empty(batch_size, dtype=np.float32)
        done_out = np.empty(batch_size, dtype=bool)
        gamma_out = np.empty(batch_size, dtype=np.float32)

        cap = self.capacity
        for b, start_idx in enumerate(idxs):
            i0 = int(start_idx)
            s_i = self._get_stack(i0)
            s_list.append(s_i)
            act_out[b] = self.actions[i0]

            r_acc = 0.0
            disc = 1.0
            done_n = False
            last_idx = i0
            for k in range(n_step):
                cur = (i0 + k) % cap
                r_acc += disc * float(self.rewards[cur])
                disc *= gamma
                last_idx = cur
                if self.dones[cur]:
                    done_n = True
                    break

            s_last = s_i if last_idx == i0 else self._get_stack(last_idx)
            sn_list.append(self._get_next_stack(last_idx, s_last))
            rew_out[b] = r_acc
            done_out[b] = done_n
            gamma_out[b] = disc

        return (
            np.stack(s_list, axis=0),
            act_out,
            rew_out,
            np.stack(sn_list, axis=0),
            done_out,
            gamma_out,
        )

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator | None = None,
        use_raw_rewards: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample contiguous in-episode sequences of length `seq_len`.

        Returns:
          s0: [B, 4, H, W] uint8 initial state stacks
          actions: [B, seq_len] int64
          rewards: [B, seq_len] float32
          target_frames: [B, seq_len, H, W] uint8 (next frame at each step t)
          dones: [B, seq_len] bool
        """
        if self.size <= seq_len + 1:
            raise ValueError(f"Buffer size {self.size} too small for seq_len={seq_len}")
        r_gen = rng if rng is not None else np.random.default_rng()

        # Contiguous valid range [0, valid_end] (ignore ring wrap-around for simplicity)
        valid_end = (self.size if self.size < self.capacity else self.capacity) - seq_len - 1
        if valid_end < 1:
            raise ValueError("Not enough contiguous transitions for sequence sampling")

        s0_list = []
        act_arr = np.empty((batch_size, seq_len), dtype=np.int64)
        rew_arr = np.empty((batch_size, seq_len), dtype=np.float32)
        tgt_arr = np.empty((batch_size, seq_len, *self.frame_shape), dtype=np.uint8)
        done_arr = np.empty((batch_size, seq_len), dtype=bool)

        rew_source = self.raw_rewards if use_raw_rewards else self.rewards
        found = 0
        attempts = 0
        max_attempts = batch_size * 50
        while found < batch_size and attempts < max_attempts:
            cand = int(r_gen.integers(0, valid_end))
            attempts += 1
            # Reject if ring pointer lies inside [cand, cand + seq_len]
            if self.size == self.capacity and (cand <= self.ptr <= cand + seq_len):
                continue
            # Reject if any intermediate step ended an episode or started a new one
            if seq_len > 1 and np.any(self.dones[cand : cand + seq_len - 1]):
                continue
            if seq_len > 1 and np.any(self.ep_starts[cand + 1 : cand + seq_len]):
                continue

            s0_list.append(self._get_stack(cand))
            act_arr[found] = self.actions[cand : cand + seq_len]
            rew_arr[found] = rew_source[cand : cand + seq_len]
            done_arr[found] = self.dones[cand : cand + seq_len]
            for t in range(seq_len):
                idx_t = cand + t
                if self.dones[idx_t]:
                    tgt_arr[found, t] = self.terminal_next_frames.get(idx_t, self.frames[idx_t])
                else:
                    tgt_arr[found, t] = self.frames[idx_t + 1]
            found += 1

        if found < batch_size:
            # Pad remainder by repeating valid samples if episodes were very short
            if found == 0:
                raise RuntimeError("Could not find any valid contiguous sequence without episode breaks")
            for k in range(found, batch_size):
                src = k % found
                s0_list.append(s0_list[src])
                act_arr[k] = act_arr[src]
                rew_arr[k] = rew_arr[src]
                tgt_arr[k] = tgt_arr[src]
                done_arr[k] = done_arr[src]

        return np.stack(s0_list, axis=0), act_arr, rew_arr, tgt_arr, done_arr

    def save(self, path: str | Path, max_transitions: int | None = None) -> None:
        """Persist replay buffer chronologically to compressed .npz archive."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self.size < self.capacity:
            order = np.arange(self.size, dtype=np.int64)
        else:
            order = (np.arange(self.capacity, dtype=np.int64) + self.ptr) % self.capacity

        if max_transitions is not None and len(order) > max_transitions:
            order = order[-int(max_transitions) :]

        n = len(order)
        ep_starts_out = self.ep_starts[order].copy()
        if n > 0:
            ep_starts_out[0] = True

        dones_out = self.dones[order].copy()
        term_keys_list = []
        term_vals_list = []
        for new_i, old_i in enumerate(order):
            if dones_out[new_i] and int(old_i) in self.terminal_next_frames:
                term_keys_list.append(new_i)
                term_vals_list.append(self.terminal_next_frames[int(old_i)])

        term_keys = np.array(term_keys_list, dtype=np.int64)
        term_vals = (
            np.stack(term_vals_list, axis=0)
            if len(term_vals_list) > 0
            else np.zeros((0, *self.frame_shape), dtype=np.uint8)
        )
        np.savez_compressed(
            p,
            frames=self.frames[order],
            actions=self.actions[order],
            rewards=self.rewards[order],
            raw_rewards=self.raw_rewards[order],
            dones=dones_out,
            ep_starts=ep_starts_out,
            term_keys=term_keys,
            term_vals=term_vals,
            ptr=np.array([0], dtype=np.int64),
            size=np.array([n], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: str | Path, capacity: int | None = None) -> "AtariReplayBuffer":
        data = np.load(path)
        n = int(data["size"][0])
        cap = max(n, capacity or n)
        buf = cls(capacity=cap, frame_shape=tuple(data["frames"].shape[1:]))
        buf.frames[:n] = data["frames"]
        buf.actions[:n] = data["actions"]
        buf.rewards[:n] = data["rewards"]
        buf.raw_rewards[:n] = data["raw_rewards"]
        buf.dones[:n] = data["dones"]
        buf.ep_starts[:n] = data["ep_starts"]
        for k, v in zip(data["term_keys"], data["term_vals"]):
            buf.terminal_next_frames[int(k)] = v
        buf.size = n
        buf.ptr = int(data["ptr"][0]) % cap
        return buf


class DoubleDQNAgent:
    """Double DQN (or vanilla Nature DQN) trainer for Atari."""

    def __init__(
        self,
        num_actions: int = 18,
        gamma: float = 0.99,
        lr: float = 1e-4,
        batch_size: int = 32,
        target_update_freq: int = 250,
        double_dqn: bool = True,
        dueling: bool = False,
        n_step: int = 3,
        loss_type: str = "mse",
        adam_eps: float = 1e-8,
        grad_clip: float = 10.0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.num_actions = num_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.double_dqn = double_dqn
        self.n_step = n_step
        self.loss_type = loss_type
        self.grad_clip = grad_clip
        self.device = torch.device(device)

        self.online_net = NatureQNetwork(4, num_actions, dueling=dueling).to(self.device)
        self.target_net = NatureQNetwork(4, num_actions, dueling=dueling).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=lr, eps=adam_eps)
        self.updates = 0
        self.last_mean_q = 0.0

    def update_step(self, buffer: AtariReplayBuffer, rng: np.random.Generator | None = None) -> float:
        """Perform one gradient step from replay buffer and return scalar TD loss."""
        if self.n_step > 1:
            s, a, r, s_next, done, gamma_n = buffer.sample_n_step(
                self.batch_size, n_step=self.n_step, gamma=self.gamma, rng=rng
            )
            g_t = torch.as_tensor(gamma_n, dtype=torch.float32, device=self.device)
        else:
            s, a, r, s_next, done = buffer.sample(self.batch_size, rng=rng)
            g_t = torch.full((self.batch_size,), self.gamma, dtype=torch.float32, device=self.device)

        s_t = torch.as_tensor(s, device=self.device)
        a_t = torch.as_tensor(a, dtype=torch.long, device=self.device)
        r_t = torch.as_tensor(r, dtype=torch.float32, device=self.device)
        sn_t = torch.as_tensor(s_next, device=self.device)
        d_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        self.online_net.train()
        q_sa = self.online_net(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.double_dqn:
                best_next_a = self.online_net(sn_t).argmax(dim=1, keepdim=True)
                q_next = self.target_net(sn_t).gather(1, best_next_a).squeeze(1)
            else:
                q_next = self.target_net(sn_t).max(dim=1).values
            target = r_t + g_t * (1.0 - d_t) * q_next

        loss = F.mse_loss(q_sa, target) if self.loss_type == "mse" else F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip > 0.0:
            nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        self.updates += 1
        self.last_mean_q = float(q_sa.detach().mean().item())
        if self.updates % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "online_state_dict": self.online_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "num_actions": self.num_actions,
            "dueling": self.online_net.dueling,
            "updates": self.updates,
            "extra": extra or {},
        }
        torch.save(payload, p)

    @classmethod
    def load_q_network(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> NatureQNetwork:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        net = NatureQNetwork(
            in_channels=4,
            num_actions=int(ckpt.get("num_actions", 18)),
            dueling=bool(ckpt.get("dueling", False)),
        ).to(device)
        net.load_state_dict(ckpt["online_state_dict"])
        net.eval()
        return net
