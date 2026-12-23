from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def zscore_standardize(logits: torch.Tensor, temp: float = 2.0, eps: float = 1e-6) -> torch.Tensor:
    """Per-sample Z-score logit standardization before softmax (Sun et al., 2024)."""
    x = logits.float()
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, unbiased=False, keepdim=True)
    return (x - mean) / ((std + eps) * float(temp))


def kl_div_per_sample(p_target: torch.Tensor, log_q_student: torch.Tensor) -> torch.Tensor:
    """Compute per-sample KL(p_target || q_student) in float32."""
    return F.kl_div(log_q_student, p_target, reduction="none").sum(dim=-1)


def dkd_per_sample(
    logits_t: torch.Tensor,
    logits_s: torch.Tensor,
    labels: torch.Tensor,
    alpha_dkd: float = 1.0,
    beta_dkd: float = 4.0,
    temp: float = 1.0,
) -> torch.Tensor:
    """Compute per-sample Decoupled Knowledge Distillation loss (TCKD + NCKD)."""
    lt = logits_t.float() / float(temp)
    ls = logits_s.float() / float(temp)

    probs_t = F.softmax(lt, dim=-1)
    probs_s = F.softmax(ls, dim=-1)

    idx = labels.view(-1, 1)
    pt_target = probs_t.gather(1, idx).clamp(1e-7, 1.0 - 1e-7)
    ps_target = probs_s.gather(1, idx).clamp(1e-7, 1.0 - 1e-7)

    b_t = torch.cat([pt_target, 1.0 - pt_target], dim=1)
    b_s = torch.cat([ps_target, 1.0 - ps_target], dim=1)
    tckd = kl_div_per_sample(b_t, torch.log(b_s))

    # Non-target distributions (mask ground-truth logit cleanly)
    mask = torch.zeros_like(lt, dtype=torch.bool).scatter_(1, idx, True)
    lt_nontarget = lt.masked_fill(mask, -1e4)
    ls_nontarget = ls.masked_fill(mask, -1e4)

    p_hat_t = F.softmax(lt_nontarget, dim=-1)
    log_p_hat_s = F.log_softmax(ls_nontarget, dim=-1)
    nckd = kl_div_per_sample(p_hat_t, log_p_hat_s)

    return float(alpha_dkd) * tckd + float(beta_dkd) * nckd


class BaselineDistillationLoss(nn.Module):
    """Unified implementation of baselines B1-B8 for controlled comparisons."""

    def __init__(self, cfg: Dict, class_counts: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.method = cfg["method"].lower()
        self.alpha_kd = float(cfg.get("alpha_kd", 0.9))
        self.temperature = float(cfg.get("temperature", 4.0))
        self.alpha_dkd = float(cfg.get("alpha_dkd", 1.0))
        self.beta_dkd = float(cfg.get("beta_dkd", 4.0))
        self.gamma = float(cfg.get("gamma", 0.5))
        self.w_min = float(cfg.get("w_min", 0.1))
        self.w_max = float(cfg.get("w_max", 2.5))
        self.ltkd_tau = float(cfg.get("ltkd_tau", 1.0))
        self.num_classes = int(cfg["num_classes"])

        if class_counts is not None:
            priors = class_counts.float().clamp(min=1.0)
            priors = priors / priors.sum()
            self.register_buffer("log_priors", torch.log(priors))
        else:
            self.register_buffer("log_priors", torch.zeros(self.num_classes, dtype=torch.float32))

    def forward(
        self,
        logits_s: torch.Tensor,
        labels: torch.Tensor,
        logits_t: Optional[torch.Tensor] = None,
        t_cal: float = 1.0,
        r_c: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Return (loss_ce_weighted, loss_kd_weighted, diagnostics_dict)."""
        ls = logits_s.float()
        loss_ce = F.cross_entropy(ls, labels)

        if self.method == "ce_scratch" or logits_t is None or self.alpha_kd <= 0.0:
            zero_kd = torch.zeros((), dtype=ls.dtype, device=ls.device)
            return loss_ce, zero_kd, {"ce": loss_ce.detach(), "kd": 0.0}

        lt = logits_t.detach().float()
        T = self.temperature

        if self.method == "vanilla_kd":
            p_t = F.softmax(lt / T, dim=-1)
            log_p_s = F.log_softmax(ls / T, dim=-1)
            loss_kd = (T * T) * kl_div_per_sample(p_t, log_p_s).mean()

        elif self.method == "kd_ts":
            lt_cal = lt / float(t_cal)
            p_t = F.softmax(lt_cal / T, dim=-1)
            log_p_s = F.log_softmax(ls / T, dim=-1)
            loss_kd = (T * T) * kl_div_per_sample(p_t, log_p_s).mean()

        elif self.method == "cwtm_kd":
            p_t_raw = F.softmax(lt, dim=-1)
            weights = p_t_raw.max(dim=-1).values
            weights = weights / (weights.mean() + 1e-6)
            p_t = F.softmax(lt / T, dim=-1)
            log_p_s = F.log_softmax(ls / T, dim=-1)
            loss_kd = (T * T) * (weights * kl_div_per_sample(p_t, log_p_s)).mean()

        elif self.method == "entropy_kd":
            p_t_raw = F.softmax(lt, dim=-1).clamp(min=1e-8)
            ent = -(p_t_raw * torch.log(p_t_raw)).sum(dim=-1)
            weights = torch.clamp(1.0 - ent / math.log(max(self.num_classes, 2)), min=0.05)
            weights = weights / (weights.mean() + 1e-6)
            p_t = F.softmax(lt / T, dim=-1)
            log_p_s = F.log_softmax(ls / T, dim=-1)
            loss_kd = (T * T) * (weights * kl_div_per_sample(p_t, log_p_s)).mean()

        elif self.method == "dkd":
            loss_kd = (T * T) * dkd_per_sample(
                lt, ls, labels, alpha_dkd=self.alpha_dkd, beta_dkd=self.beta_dkd, temp=T
            ).mean()

        elif self.method == "lskd":
            zt = zscore_standardize(lt, temp=T)
            zs = zscore_standardize(ls, temp=T)
            p_t = F.softmax(zt, dim=-1)
            log_p_s = F.log_softmax(zs, dim=-1)
            loss_kd = (T * T) * kl_div_per_sample(p_t, log_p_s).mean()

        elif self.method == "ltkd":
            # Balanced logit-adjusted teacher distribution for long-tailed KD
            lt_bal = lt - self.ltkd_tau * self.log_priors.to(lt.device).unsqueeze(0)
            p_t = F.softmax(lt_bal / T, dim=-1)
            log_p_s = F.log_softmax(ls / T, dim=-1)
            loss_kd = (T * T) * kl_div_per_sample(p_t, log_p_s).mean()

        elif self.method == "sekb_single":
            p_t_raw = F.softmax(lt, dim=-1)
            preds_t = p_t_raw.argmax(dim=-1)
            s_i = p_t_raw.gather(1, labels.view(-1, 1)).squeeze(1)
            p_t_soft = F.softmax(lt / T, dim=-1)
            one_hot = F.one_hot(labels, num_classes=self.num_classes).float()
            is_err = (preds_t != labels).unsqueeze(1)
            refined_t = torch.where(is_err, s_i.unsqueeze(1) * p_t_soft + (1.0 - s_i.unsqueeze(1)) * one_hot, p_t_soft)
            log_p_s = F.log_softmax(ls / T, dim=-1)
            loss_kd = (T * T) * kl_div_per_sample(refined_t, log_p_s).mean()

        elif self.method == "rwkd_naive":
            if r_c is None:
                raise ValueError("rwkd_naive requires class competence tensor r_c.")
            p_t_raw = F.softmax(lt, dim=-1)
            s_i = p_t_raw.gather(1, labels.view(-1, 1)).squeeze(1).clamp(min=1e-6)
            r_y = r_c.to(lt.device)[labels]
            w_raw = torch.clamp(r_y * (s_i ** self.gamma), self.w_min, self.w_max)
            weights = w_raw / (w_raw.mean() + 1e-6)
            p_t = F.softmax(lt / T, dim=-1)
            log_p_s = F.log_softmax(ls / T, dim=-1)
            loss_kd = (T * T) * (weights * kl_div_per_sample(p_t, log_p_s)).mean()

        else:
            raise ValueError(f"Unknown baseline method: {self.method}")

        w_ce = (1.0 - self.alpha_kd) * loss_ce
        w_kd = self.alpha_kd * loss_kd
        return w_ce, w_kd, {"ce": loss_ce.detach(), "kd": loss_kd.detach()}
