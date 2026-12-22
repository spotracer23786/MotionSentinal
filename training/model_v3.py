"""Version 3 CV-residual heteroscedastic trajectory & uncertainty model (P6.4).

Kept completely separate from ``training/model.py`` (RoadwiseLSTM v2) and
``checkpoints/roadwise_lstm_v2.pth`` so the P5 baseline remains immutable.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RoadwiseGRU_v3(nn.Module):
    """Residual velocity-anchored GRU outputting (mu_x, mu_y, log_var_x, log_var_y).

    Predicts nonlinear residual corrections relative to Constant Velocity
    extrapolation plus step-wise log-variance for uncertainty calibration.
    """

    def __init__(
        self,
        input_size: int = 4,
        hidden_size: int = 128,
        num_layers: int = 2,
        horizon: int = 30,
        dropout: float = 0.15,
        dt: float = 0.1,
    ) -> None:
        super().__init__()
        self.horizon = int(horizon)
        self.dt = float(dt)

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.SiLU(),
            nn.Linear(128, self.horizon * 4),
        )
        # Initialize residual displacement near zero so early training starts near CV.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, 0.0)

        times = torch.arange(1, self.horizon + 1, dtype=torch.float32) * self.dt
        self.register_buffer("future_times", times.view(1, self.horizon, 1))

    def forward(
        self,
        x_norm: torch.Tensor,
        raw_last_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x_norm: Standardized (B, 50, 4) history.
            raw_last_vel: Unnormalized (B, 2) velocity at last observed step (m/s).

        Returns:
            mu_pos: (B, 30, 2) predicted world-offset displacements (m).
            log_var: (B, 30, 2) clamped per-axis log variance ln(m^2).
        """
        out, _ = self.gru(x_norm)
        h = self.norm(out[:, -1, :])
        raw_out = self.head(h).view(-1, self.horizon, 4)

        delta_mu = raw_out[..., :2]
        log_var = torch.clamp(raw_out[..., 2:], min=-6.0, max=4.5)

        cv_pos = self.future_times * raw_last_vel.unsqueeze(1)
        mu_pos = cv_pos + delta_mu
        return mu_pos, log_var
