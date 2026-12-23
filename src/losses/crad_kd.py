from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.calibration.prototype_tracker import EMAPrototypeTracker
from .baselines import dkd_per_sample, kl_div_per_sample, zscore_standardize


class CRADKDLoss(nn.Module):
    """Calibrated Reliability-Aware and Conflict-Free Decoupled Distillation (CRAD-KD)."""

    def __init__(self, cfg: Dict, ir: int = 1, teacher_feat_dim: int = 512) -> None:
        super().__init__()
        self.num_classes = int(cfg["num_classes"])
        self.ir = int(ir)

        self.alpha_kd = float(cfg.get("alpha_kd", 0.7))
        self.temperature = float(cfg.get("temperature", 2.0))
        self.alpha_dkd = float(cfg.get("alpha_dkd", 1.0))
        self.beta_dkd = float(cfg.get("beta_dkd", 4.0))

        # Reliability mode: auto -> val_competence for IR=1, ema_prototype for IR>1 (no oracle val leakage)
        rel_mode = str(cfg.get("reliability_mode", "auto")).lower()
        if rel_mode == "auto":
            rel_mode = "val_competence" if self.ir <= 1 else "ema_prototype"
        self.reliability_mode = rel_mode

        phi_cfg = cfg.get("phi", None)
        self.phi = (1.0 if self.ir <= 1 else 0.5) if phi_cfg is None else float(phi_cfg)
        self.gamma = float(cfg.get("gamma", 0.5))
        self.w_min = float(cfg.get("w_min", 0.1))
        self.w_max = float(cfg.get("w_max", 2.5))

        # Ablation toggles
        self.use_temp_scaling = bool(cfg.get("use_temp_scaling", True))
        self.use_zscore = bool(cfg.get("use_zscore", True))
        self.use_tail_comp = bool(cfg.get("use_tail_comp", True))
        self.use_error_correction = bool(cfg.get("use_error_correction", True))

        self.proto_tracker: Optional[EMAPrototypeTracker] = None
        if self.reliability_mode in ("ema_prototype", "hybrid"):
            self.proto_tracker = EMAPrototypeTracker(
                num_classes=self.num_classes,
                feature_dim=teacher_feat_dim,
                momentum=float(cfg.get("proto_momentum", 0.9)),
                tau_p=float(cfg.get("proto_tau", 0.5)),
                delta_0=float(cfg.get("delta_0", 0.05)),
            )

    def forward(
        self,
        logits_s: torch.Tensor,
        labels: torch.Tensor,
        logits_t: torch.Tensor,
        feats_t: Optional[torch.Tensor] = None,
        t_cal: float = 1.0,
        r_c_val: Optional[torch.Tensor] = None,
        m_c_val: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        """Compute (weighted_ce, weighted_kd, diagnostics)."""
        ls = logits_s.float()
        lt = logits_t.detach().float()
        loss_ce = F.cross_entropy(ls, labels)

        # Stage 1: Post-hoc teacher calibration
        eff_t_cal = float(t_cal) if self.use_temp_scaling else 1.0
        v_t = lt / eff_t_cal
        q_t_cal = F.softmax(v_t, dim=-1)
        preds_t = q_t_cal.argmax(dim=-1)
        s_prob = q_t_cal.gather(1, labels.view(-1, 1)).squeeze(1).clamp(min=1e-6)

        # Stage 2: Reliability signals (Val-calibrated or EMA Prototype-aligned)
        if self.reliability_mode == "val_competence":
            if r_c_val is None or m_c_val is None:
                raise ValueError("val_competence mode requires r_c_val and m_c_val.")
            r_c = r_c_val.to(ls.device)
            m_c = m_c_val.to(ls.device)
            s_inst = s_prob
        elif self.reliability_mode == "ema_prototype":
            if self.proto_tracker is None or feats_t is None:
                raise ValueError("ema_prototype mode requires teacher features and initialized proto_tracker.")
            if self.training:
                self.proto_tracker.update(feats_t, q_t_cal, labels)
            r_c, m_c, s_proto, u_i = self.proto_tracker.compute_signals(feats_t, q_t_cal, labels)
            # Combine calibrated GT support with prototype radial alignment & certainty
            s_inst = torch.clamp(0.5 * s_prob + 0.5 * (u_i * s_proto), min=1e-6)
        elif self.reliability_mode == "hybrid":
            if self.proto_tracker is None or feats_t is None or r_c_val is None or m_c_val is None:
                raise ValueError("hybrid mode requires both val profiles and teacher features.")
            if self.training:
                self.proto_tracker.update(feats_t, q_t_cal, labels)
            _, _, s_proto, _ = self.proto_tracker.compute_signals(feats_t, q_t_cal, labels)
            r_c = r_c_val.to(ls.device)
            m_c = m_c_val.to(ls.device)
            s_inst = torch.clamp(0.5 * s_prob + 0.5 * s_proto, min=1e-6)
        else:
            raise ValueError(f"Unsupported reliability_mode: {self.reliability_mode}")

        phi = self.phi if self.use_tail_comp else 1.0
        class_term = phi * r_c[labels] + (1.0 - phi) * m_c[labels]
        w_raw = torch.clamp(class_term * (s_inst ** self.gamma), self.w_min, self.w_max)
        w_norm = w_raw / (w_raw.mean() + 1e-6)

        # Stage 3: Z-score standardization & reliable/erroneous partition
        tau = self.temperature if self.use_zscore else 4.0
        if self.use_zscore:
            zt = zscore_standardize(v_t, temp=tau)
            zs = zscore_standardize(ls, temp=tau)
            eff_temp = 1.0
        else:
            zt = v_t
            zs = ls
            eff_temp = tau

        reliable_mask = preds_t == labels
        err_mask = ~reliable_mask
        bsz = ls.size(0)

        # Compute both branches at fixed shape to avoid CUDA mask synchronization.
        dkd = tau**2 * dkd_per_sample(zt, zs, labels, self.alpha_dkd, self.beta_dkd, eff_temp)
        correction = torch.zeros_like(dkd)
        if self.use_error_correction:
            peak = preds_t[:,None]
            other = (v_t.sum(1,keepdim=True)-v_t.gather(1,peak))/(self.num_classes-1)
            supp = v_t.scatter(1,peak,other)
            supp = zscore_standardize(supp,temp=tau) if self.use_zscore else supp/tau
            p = s_prob[:,None]*supp.softmax(1)
            p.scatter_add_(1,labels[:,None],1-s_prob[:,None])
            correction = tau**2 * kl_div_per_sample(p,(zs/eff_temp).log_softmax(1))
        loss_kd = torch.where(reliable_mask,w_norm*dkd,correction).mean()
        w_ce = (1.0 - self.alpha_kd) * loss_ce
        w_kd = self.alpha_kd * loss_kd

        diag = {
            "ce": loss_ce.detach(),
            "kd": loss_kd.detach(),
            "reliable_frac": reliable_mask.float().mean().detach(),
            "w_mean": w_raw.mean().detach(),
        }
        return w_ce, w_kd, diag
