from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def compute_tail_compensation(class_competence: torch.Tensor, delta_0: float = 0.05) -> torch.Tensor:
    """Compute normalized inverse-competence tail compensation m_c."""
    raw = torch.sqrt(torch.clamp(1.0 - class_competence, min=0.0) + delta_0)
    return raw / (raw.mean() + 1e-8)


@torch.no_grad()
def compute_class_competence(
    val_logits: torch.Tensor,
    val_labels: torch.Tensor,
    num_classes: int,
    t_cal: float = 1.0,
    lambda_lap: float = 2.0,
    delta_0: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Laplace-smoothed validation class competence r_c and tail compensation m_c."""
    probs = F.softmax(val_logits.float() / float(t_cal), dim=-1)
    preds = probs.argmax(dim=-1)
    correct = (preds == val_labels).float()
    global_acc = float(correct.mean().item())

    r_c = torch.zeros(num_classes, dtype=torch.float32, device=val_logits.device)
    for c in range(num_classes):
        mask = val_labels == c
        n_c = float(mask.sum().item())
        corr_c = float(correct[mask].sum().item()) if n_c > 0 else 0.0
        r_c[c] = (corr_c + lambda_lap * global_acc) / (n_c + lambda_lap)

    m_c = compute_tail_compensation(r_c, delta_0=delta_0)
    return r_c.cpu(), m_c.cpu()
