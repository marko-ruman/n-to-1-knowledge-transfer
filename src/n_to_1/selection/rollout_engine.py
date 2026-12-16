"""Batched model-based rollout evaluator for tabular and neural candidates."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Sequence

import numpy as np
import torch

from n_to_1.types import CandidateDiagnostics, CandidateSkill, SelectionConfig, Transition


def _is_tabular_candidate(candidate: CandidateSkill) -> bool:
    return isinstance(candidate.q_fn, np.ndarray)


def _to_state_tensor(states: Sequence[Any], device: torch.device) -> torch.Tensor:
    """Convert a sequence of states (uint8 [0..255] or float [0..1]) into [B, ...] float32."""
    arr = np.asarray(states)
    t = torch.as_tensor(arr, device=device)
    if t.dtype == torch.uint8:
        t = t.float().div_(255.0)
    else:
        t = t.float()
        if t.numel() > 0 and t.max() > 1.5:
            t = t / 255.0
    return t


def evaluate_candidates_tabular(
    candidates: Sequence[CandidateSkill],
    transitions: Sequence[Transition],
    config: SelectionConfig,
    override_model: Any = None,
    skip_rollouts: bool = False,
) -> tuple[list[CandidateDiagnostics], int | None]:
    """Vectorized evaluation of all tabular candidates over the last M transitions."""
    if not transitions:
        raise ValueError("transitions must be non-empty")
    batch = list(transitions[-config.batch_M :])
    M = len(batch)
    L = config.horizon_L
    gamma = config.gamma

    s_k = np.array([int(tr.state) for tr in batch], dtype=np.int64)
    a_k = np.array([int(tr.action) for tr in batch], dtype=np.int64)
    r_k = np.array([float(tr.reward) for tr in batch], dtype=np.float64)
    s_next_k = np.array([int(tr.next_state) for tr in batch], dtype=np.int64)
    d_k = np.array([1.0 if tr.done else 0.0 for tr in batch], dtype=np.float64)

    # Pre-compute 1-step model errors for each candidate's own model
    model_errors: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for cand in candidates:
        m_obj = cand.env_model
        if m_obj is None:
            z = np.zeros(M, dtype=np.float64)
            model_errors.append((z, z, z, z))
        elif hasattr(m_obj, "one_step_error_batch"):
            eps_s, eps_r, eps_d = m_obj.one_step_error_batch(s_k, a_k, r_k, s_next_k, d_k)
            eps_m = config.w_s * eps_s + config.w_r * eps_r + config.w_d * eps_d
            model_errors.append((eps_s, eps_r, eps_d, eps_m))
        else:
            eps_s = np.zeros(M, dtype=np.float64)
            eps_r = np.zeros(M, dtype=np.float64)
            eps_d = np.zeros(M, dtype=np.float64)
            for k in range(M):
                es, er, ed = m_obj.one_step_error(
                    int(s_k[k]), int(a_k[k]), float(r_k[k]), int(s_next_k[k]), bool(d_k[k] > 0.5)
                )
                eps_s[k], eps_r[k], eps_d[k] = es, er, ed
            eps_m = config.w_s * eps_s + config.w_r * eps_r + config.w_d * eps_d
            model_errors.append((eps_s, eps_r, eps_d, eps_m))

    best_model_idx: int | None = None
    valid_model_indices = [i for i, c in enumerate(candidates) if c.env_model is not None]
    if valid_model_indices:
        best_model_idx = min(valid_model_indices, key=lambda i: float(np.mean(model_errors[i][3])))

    diagnostics: list[CandidateDiagnostics] = []
    for i, cand in enumerate(candidates):
        q_table: np.ndarray = cand.q_fn
        eps_s, eps_r, eps_d, eps_m = model_errors[i]

        if override_model is not None:
            rollout_model = override_model
            model_used = getattr(override_model, "name", "override")
        elif config.coupled or best_model_idx is None:
            rollout_model = cand.env_model
            model_used = cand.name
        else:
            rollout_model = candidates[best_model_idx].env_model
            model_used = candidates[best_model_idx].name

        pi_q = np.argmax(q_table, axis=1)
        q_max_table = q_table[np.arange(q_table.shape[0]), pi_q]

        q_next_max = q_max_table[s_next_k]
        td_1step = np.abs(q_table[s_k, a_k] - (r_k + gamma * (1.0 - d_k) * q_next_max))

        if skip_rollouts or rollout_model is None:
            q_val_arr = q_max_table[s_k] if config.rollout_start == "s_k" else (1.0 - d_k) * q_max_table[s_next_k]
            diagnostics.append(
                CandidateDiagnostics(
                    name=cand.name,
                    index=i,
                    td_1step=float(np.mean(td_1step)),
                    eps_s=float(np.mean(eps_s)),
                    eps_r=float(np.mean(eps_r)),
                    eps_d=float(np.mean(eps_d)),
                    eps_m=float(np.mean(eps_m)),
                    delta_raw=0.0,
                    delta_corrected=0.0,
                    delta_signed_mean=0.0,
                    delta_l1=0.0,
                    q_val=float(np.mean(q_val_arr)),
                    g_pure=0.0,
                    g_boot=float(np.mean(q_val_arr)),
                    trunc_denom_mean=1.0,
                    model_used=model_used,
                )
            )
            continue

        if config.rollout_start == "s_k":
            s_bar = s_k.copy()
            alive = np.ones(M, dtype=np.float64)
        else:
            s_bar = s_next_k.copy()
            alive = 1.0 - d_k

        q_val_arr = alive * q_max_table[s_bar]
        delta_signed_arr = np.zeros(M, dtype=np.float64)
        delta_l1_arr = np.zeros(M, dtype=np.float64)
        g_pure_arr = np.zeros(M, dtype=np.float64)

        has_batch_step = hasattr(rollout_model, "rollout_step_batch")
        for j in range(L):
            a_bar = pi_q[s_bar]
            q_curr = q_max_table[s_bar]
            if has_batch_step:
                s_bar_next, r_bar, d_bar = rollout_model.rollout_step_batch(s_bar, a_bar)
            else:
                s_bar_next = np.empty(M, dtype=np.int64)
                r_bar = np.empty(M, dtype=np.float64)
                d_bar = np.empty(M, dtype=np.float64)
                for k in range(M):
                    ns_k, rb_k, db_k = rollout_model.rollout_step(int(s_bar[k]), int(a_bar[k]))
                    s_bar_next[k], r_bar[k], d_bar[k] = ns_k, rb_k, db_k

            q_bar_next = (1.0 - d_bar) * q_max_table[s_bar_next]
            td_j = q_curr - (r_bar + gamma * q_bar_next)

            disc = gamma**j
            w_alive = alive * disc
            delta_signed_arr += w_alive * td_j
            delta_l1_arr += w_alive * np.abs(td_j)
            g_pure_arr += w_alive * r_bar

            alive = alive * (1.0 - d_bar)
            s_bar = s_bar_next
            if np.all(alive <= 1e-12):
                break

        g_boot_arr = g_pure_arr + alive * (gamma**L) * q_max_table[s_bar]
        trunc_denom_arr = np.maximum(1.0 - alive * (gamma**L), 1e-6)

        delta_raw_arr = np.abs(delta_signed_arr) if config.error_mode == "signed_abs" else delta_l1_arr
        delta_corr_arr = delta_raw_arr / trunc_denom_arr

        diagnostics.append(
            CandidateDiagnostics(
                name=cand.name,
                index=i,
                td_1step=float(np.mean(td_1step)),
                eps_s=float(np.mean(eps_s)),
                eps_r=float(np.mean(eps_r)),
                eps_d=float(np.mean(eps_d)),
                eps_m=float(np.mean(eps_m)),
                delta_raw=float(np.mean(delta_raw_arr)),
                delta_corrected=float(np.mean(delta_corr_arr)),
                delta_signed_mean=float(np.mean(delta_signed_arr)),
                delta_l1=float(np.mean(delta_l1_arr)),
                q_val=float(np.mean(q_val_arr)),
                g_pure=float(np.mean(g_pure_arr)),
                g_boot=float(np.mean(g_boot_arr)),
                trunc_denom_mean=float(np.mean(trunc_denom_arr)),
                model_used=model_used,
            )
        )

    return diagnostics, best_model_idx


def evaluate_candidates_neural(
    candidates: Sequence[CandidateSkill],
    transitions: Sequence[Transition],
    config: SelectionConfig,
    device: torch.device | str | None = None,
    override_model: Any = None,
    skip_rollouts: bool = False,
) -> tuple[list[CandidateDiagnostics], int | None]:
    """Batched GPU/CPU rollout evaluation for neural Q-networks and world models."""
    if not transitions:
        raise ValueError("transitions must be non-empty")
    batch = list(transitions[-config.batch_M :])
    M = len(batch)
    L = config.horizon_L
    gamma = config.gamma

    if device is None:
        first_param = next(candidates[0].q_fn.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")
    else:
        dev = torch.device(device)

    s_k = _to_state_tensor([tr.state for tr in batch], dev)
    s_next_k = _to_state_tensor([tr.next_state for tr in batch], dev)
    a_k = torch.tensor([int(tr.action) for tr in batch], dtype=torch.long, device=dev)
    r_k = torch.tensor([float(tr.reward) for tr in batch], dtype=torch.float32, device=dev)
    d_k = torch.tensor([1.0 if tr.done else 0.0 for tr in batch], dtype=torch.float32, device=dev)

    use_autocast = config.use_bf16 and dev.type == "cuda"
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_autocast else nullcontext()

    # Cache 1-step model errors by model object id
    model_err_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    cand_model_errs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    with torch.inference_mode():
        with amp_ctx:
            for cand in candidates:
                if cand.env_model is None:
                    zeros = torch.zeros(M, dtype=torch.float32, device=dev)
                    cand_model_errs.append((zeros, zeros, zeros, zeros))
                else:
                    mid = id(cand.env_model)
                    if mid not in model_err_cache:
                        cand.env_model.eval()
                        es, er, ed = cand.env_model.predict_one_step_errors(s_k, a_k, r_k, s_next_k, d_k)
                        es = es.float()
                        er = er.float()
                        ed = ed.float()
                        em = config.w_s * es + config.w_r * er + config.w_d * ed
                        model_err_cache[mid] = (es, er, ed, em)
                    cand_model_errs.append(model_err_cache[mid])

            best_model_idx: int | None = None
            valid_model_indices = [i for i, c in enumerate(candidates) if c.env_model is not None]
            if valid_model_indices:
                best_model_idx = min(
                    valid_model_indices, key=lambda i: float(cand_model_errs[i][3].mean().item())
                )

            diagnostics: list[CandidateDiagnostics | None] = [None] * len(candidates)
            # Determine rollout model per candidate and group by model id for batched stepping
            rollout_models: list[Any] = []
            model_names: list[str] = []
            td_1steps: list[torch.Tensor] = []
            q_sk_maxs: list[torch.Tensor] = []
            groups: dict[int, list[int]] = {}

            for i, cand in enumerate(candidates):
                q_net = cand.q_fn
                q_net.eval()

                if override_model is not None:
                    rm = override_model
                    mname = getattr(override_model, "name", "override")
                elif config.coupled or best_model_idx is None:
                    rm = cand.env_model
                    mname = cand.name
                else:
                    rm = candidates[best_model_idx].env_model
                    mname = candidates[best_model_idx].name

                rollout_models.append(rm)
                model_names.append(mname)

                q_sk_all = q_net(s_k).float()
                q_sk_ak = q_sk_all.gather(1, a_k.unsqueeze(1)).squeeze(1)
                q_snext_max = q_net(s_next_k).float().max(dim=1).values
                td_1steps.append(torch.abs(q_sk_ak - (r_k + gamma * (1.0 - d_k) * q_snext_max)))
                q_sk_maxs.append(q_sk_all.max(dim=1).values)

                if not skip_rollouts and rm is not None:
                    groups.setdefault(id(rm), []).append(i)

            # Collect tensor summaries [N, 12] to avoid per-candidate GPU->CPU syncs
            per_cand_stats: dict[int, list[torch.Tensor]] = {}
            for i in range(len(candidates)):
                if skip_rollouts or rollout_models[i] is None:
                    es, er, ed, em = cand_model_errs[i]
                    qv = q_sk_maxs[i]
                    z = torch.zeros((), dtype=torch.float32, device=dev)
                    o = torch.ones((), dtype=torch.float32, device=dev)
                    per_cand_stats[i] = [
                        td_1steps[i].mean(), es.mean(), er.mean(), ed.mean(), em.mean(),
                        z, z, z, z, qv.mean(), z, qv.mean(), o,
                    ]

            for _, idxs in groups.items():
                rm = rollout_models[idxs[0]]
                rm.eval()
                G = len(idxs)
                if config.rollout_start == "s_k":
                    s_base = s_k
                    alive_base = torch.ones(M, dtype=torch.float32, device=dev)
                else:
                    s_base = s_next_k
                    alive_base = 1.0 - d_k

                s_grp = s_base.repeat(G, 1, 1, 1)
                alive_grp = alive_base.repeat(G)
                alive0_grp = alive_grp.clone()

                q_curr_chunks = [candidates[idx].q_fn(s_base).float() for idx in idxs]
                q_curr_grp = torch.cat(q_curr_chunks, dim=0)
                q_val_grp = alive0_grp * q_curr_grp.max(dim=1).values

                delta_signed = torch.zeros(G * M, dtype=torch.float32, device=dev)
                delta_l1 = torch.zeros(G * M, dtype=torch.float32, device=dev)
                g_pure = torch.zeros(G * M, dtype=torch.float32, device=dev)

                for j in range(L):
                    q_curr_max, a_bar_grp = q_curr_grp.max(dim=1)
                    s_next_grp, r_bar_grp, d_bar_grp = rm.step(s_grp, a_bar_grp)
                    r_bar_grp = r_bar_grp.float()
                    d_bar_grp = d_bar_grp.float().clamp(0.0, 1.0)

                    s_next_chunks = s_next_grp.split(M, dim=0)
                    q_next_chunks = [candidates[idx].q_fn(sn_c).float() for idx, sn_c in zip(idxs, s_next_chunks)]
                    q_next_grp = torch.cat(q_next_chunks, dim=0)
                    q_next_max = (1.0 - d_bar_grp) * q_next_grp.max(dim=1).values
                    td_j = q_curr_max - (r_bar_grp + gamma * q_next_max)

                    disc = gamma**j
                    delta_signed = delta_signed + alive_grp * disc * td_j
                    delta_l1 = delta_l1 + alive_grp * disc * torch.abs(td_j)
                    g_pure = g_pure + alive_grp * disc * r_bar_grp

                    alive_grp = alive_grp * (1.0 - d_bar_grp)
                    s_grp = s_next_grp
                    q_curr_grp = q_next_grp

                g_boot_grp = g_pure + alive_grp * (gamma**L) * q_curr_grp.max(dim=1).values
                trunc_denom_grp = torch.clamp(1.0 - alive_grp * (gamma**L), min=1e-6)
                delta_raw_grp = torch.abs(delta_signed) if config.error_mode == "signed_abs" else delta_l1
                delta_corr_grp = delta_raw_grp / trunc_denom_grp

                for g_pos, idx in enumerate(idxs):
                    sl = slice(g_pos * M, (g_pos + 1) * M)
                    es, er, ed, em = cand_model_errs[idx]
                    per_cand_stats[idx] = [
                        td_1steps[idx].mean(),
                        es.mean(),
                        er.mean(),
                        ed.mean(),
                        em.mean(),
                        delta_raw_grp[sl].mean(),
                        delta_corr_grp[sl].mean(),
                        delta_signed[sl].mean(),
                        delta_l1[sl].mean(),
                        q_val_grp[sl].mean(),
                        g_pure[sl].mean(),
                        g_boot_grp[sl].mean(),
                        trunc_denom_grp[sl].mean(),
                    ]

            stacked = torch.stack([torch.stack(per_cand_stats[i]) for i in range(len(candidates))], dim=0).cpu().tolist()
            for i, cand in enumerate(candidates):
                row = stacked[i]
                diagnostics[i] = CandidateDiagnostics(
                    name=cand.name,
                    index=i,
                    td_1step=row[0],
                    eps_s=row[1],
                    eps_r=row[2],
                    eps_d=row[3],
                    eps_m=row[4],
                    delta_raw=row[5],
                    delta_corrected=row[6],
                    delta_signed_mean=row[7],
                    delta_l1=row[8],
                    q_val=row[9],
                    g_pure=row[10],
                    g_boot=row[11],
                    trunc_denom_mean=row[12],
                    model_used=model_names[i],
                )

    return [d for d in diagnostics if d is not None], best_model_idx


def evaluate_candidates(
    candidates: Sequence[CandidateSkill],
    transitions: Sequence[Transition],
    config: SelectionConfig,
    device: torch.device | str | None = None,
    override_model: Any = None,
    skip_rollouts: bool = False,
) -> tuple[list[CandidateDiagnostics], int | None]:
    """Dispatch candidate evaluation to tabular or neural rollout engine."""
    if not candidates:
        raise ValueError("candidates must be non-empty")
    if _is_tabular_candidate(candidates[0]):
        return evaluate_candidates_tabular(
            candidates, transitions, config, override_model=override_model, skip_rollouts=skip_rollouts
        )
    return evaluate_candidates_neural(
        candidates, transitions, config, device=device, override_model=override_model, skip_rollouts=skip_rollouts
    )
