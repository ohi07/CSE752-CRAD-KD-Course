from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn


def _flatten_grads(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def backward_with_gcr(
    loss_ce_weighted: torch.Tensor,
    loss_kd_weighted: torch.Tensor,
    model: nn.Module,
    scaler: torch.amp.GradScaler,
    use_gcr: bool = True,
    delta_gcr: float = 0.0,
) -> Dict[str, float]:
    """Perform backward pass with optional head-only Gradient Conflict Resolution (GCR).

    Supports both FP32 and FP16 AMP GradScaler cleanly without double-backward on the backbone.
    """
    if not use_gcr:
        total_loss = loss_ce_weighted + loss_kd_weighted
        scaler.scale(total_loss).backward()
        return {"conflict": 0.0, "cosine_sim": 1.0}

    head_params: List[nn.Parameter] = [p for p in model.get_head_parameters() if p.requires_grad]
    head_ids = {id(p) for p in head_params}
    backbone_params: List[nn.Parameter] = [
        p for p in model.parameters() if p.requires_grad and id(p) not in head_ids
    ]

    # Compute exact unscaled gradients for CE and KD w.r.t. head parameters
    g_ce_list = torch.autograd.grad(
        loss_ce_weighted, head_params, retain_graph=True, allow_unused=True
    )
    g_kd_list = torch.autograd.grad(
        loss_kd_weighted, head_params, retain_graph=True, allow_unused=True
    )

    g_ce_clean = [
        g.detach().float() if g is not None else torch.zeros_like(p, dtype=torch.float32)
        for g, p in zip(g_ce_list, head_params)
    ]
    g_kd_clean = [
        g.detach().float() if g is not None else torch.zeros_like(p, dtype=torch.float32)
        for g, p in zip(g_kd_list, head_params)
    ]

    v_ce = _flatten_grads(g_ce_clean)
    v_kd = _flatten_grads(g_kd_clean)

    norm_ce = torch.norm(v_ce, p=2)
    norm_kd = torch.norm(v_kd, p=2)
    dot = torch.dot(v_ce, v_kd)
    cos_sim = dot / (norm_ce * norm_kd + 1e-8)

    conflict = ((cos_sim < delta_gcr) & (norm_ce > 1e-8)).float()
    proj_coeff = conflict * dot / (norm_ce.square()+1e-8)
    g_kd_proj = [gk-proj_coeff*gc for gk,gc in zip(g_kd_clean,g_ce_clean)]

    # Backpropagate backbone parameters via GradScaler (populates ONLY backbone_params.grad)
    total_loss = loss_ce_weighted + loss_kd_weighted
    if backbone_params:
        torch.autograd.backward(scaler.scale(total_loss), inputs=backbone_params)

    # Populate head_params.grad scaled identically to GradScaler so scaler.step(opt) unscales uniformly
    scale_factor = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
    for p, gc, gk in zip(head_params, g_ce_clean, g_kd_proj):
        combined = ((gc + gk) * scale_factor).to(dtype=p.dtype)
        if p.grad is None:
            p.grad = combined
        else:
            p.grad = p.grad + combined

    return {"conflict": conflict, "cosine_sim": cos_sim}
