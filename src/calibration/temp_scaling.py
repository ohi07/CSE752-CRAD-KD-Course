from __future__ import annotations

import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling fitted via L-BFGS on validation logits."""

    def __init__(self, init_temp: float = 1.0, min_temp: float = 0.5, max_temp: float = 10.0) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.log(torch.tensor([init_temp], dtype=torch.float32)))
        self.min_temp = min_temp
        self.max_temp = max_temp

    @property
    def temperature(self) -> float:
        t = torch.exp(self.log_temp).clamp(self.min_temp, self.max_temp)
        return float(t.item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        t = torch.exp(self.log_temp).clamp(self.min_temp, self.max_temp)
        return logits / t

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, lr: float = 0.01, max_iter: int = 50) -> float:
        """Fit optimal T_cal* minimizing validation NLL."""
        device = val_logits.device
        self.to(device)
        logits_fp32 = val_logits.detach().float()
        labels = val_labels.detach().long()
        criterion = nn.CrossEntropyLoss()

        optimizer = torch.optim.LBFGS([self.log_temp], lr=lr, max_iter=max_iter)

        def _closure():
            optimizer.zero_grad()
            t = torch.exp(self.log_temp).clamp(self.min_temp, self.max_temp)
            loss = criterion(logits_fp32 / t, labels)
            loss.backward()
            return loss

        optimizer.step(_closure)
        with torch.no_grad():
            clamped = torch.exp(self.log_temp).clamp(self.min_temp, self.max_temp)
            self.log_temp.copy_(torch.log(clamped))
        return self.temperature
