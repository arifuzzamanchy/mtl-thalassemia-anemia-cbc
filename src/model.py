"""
Multi-Task Learning model for joint thalassemia carrier detection
and WHO anemia severity prediction from six routine CBC parameters.

Reference for uncertainty-based loss weighting:
    Kendall, A., Gal, Y., & Cipolla, R. (2018). Multi-task learning
    using uncertainty to weigh losses for scene geometry and
    semantics. CVPR 2018.
"""

import torch
import torch.nn as nn


class MTLModel(nn.Module):
    """
    Hard-parameter-sharing Multi-Task Learning model.

    Architecture
    ------------
    Shared backbone : 6 -> 256 -> 128 -> 64   (BatchNorm + ReLU + Dropout)
    Task 1 head     : 64 -> 32 -> 2           (binary: thalassemia carrier)
    Task 2 head     : 64 -> 32 -> 4           (4-class: WHO anemia severity)

    Loss weighting is learned automatically via two log-variance
    parameters (uncertainty weighting), rather than fixed by hand.
    """

    def __init__(self, input_dim: int = 6):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
        )

        self.task1_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(32, 2),
        )

        self.task2_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(32, 4),
        )

        # Learnable task-uncertainty parameters (Kendall et al., 2018)
        self.log_var1 = nn.Parameter(torch.zeros(1))
        self.log_var2 = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor):
        shared = self.shared(x)
        return self.task1_head(shared), self.task2_head(shared)

    def uncertainty_loss(self, loss1: torch.Tensor, loss2: torch.Tensor) -> torch.Tensor:
        """
        L = (1 / 2*sigma1^2) * L1 + log(sigma1)
          + (1 / 2*sigma2^2) * L2 + log(sigma2)
        """
        precision1 = torch.exp(-self.log_var1)
        precision2 = torch.exp(-self.log_var2)
        return (
            precision1 * loss1 + self.log_var1
            + precision2 * loss2 + self.log_var2
        )
