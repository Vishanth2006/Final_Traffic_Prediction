import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------
# Constrained Attention Module
# --------------------------------------------------
class ConstrainedAttention(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()

        # Learn attention scores per feature
        self.attn_linear = nn.Linear(feature_dim, feature_dim)

    def forward(self, H):
        """
        H: (B, N, F)
        """
        # Compute raw attention scores
        scores = self.attn_linear(H)          # (B, N, F)

        # Softmax along feature dimension (constraint)
        weights = F.softmax(scores, dim=-1)  # (B, N, F)

        # Apply attention
        H_attended = H * weights              # (B, N, F)

        return H_attended
