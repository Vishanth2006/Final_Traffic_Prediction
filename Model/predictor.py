import torch
import torch.nn as nn

class PredictionHead(nn.Module):
    def __init__(self, input_dim, horizon):
        super().__init__()
        self.fc = nn.Linear(input_dim, horizon)

    def forward(self, H):
        """
        H: (B, N, F)
        """
        out = self.fc(H)              # (B, N, H)
        return out.permute(0, 2, 1)   # (B, H, N)
