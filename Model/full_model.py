import torch
import torch.nn as nn

from Model.kgcn import KGCN
from Model.temporal import TemporalTCN
from Model.attention import ConstrainedAttention
from Model.predictor import PredictionHead


class TrafficForecastModel(nn.Module):
    def __init__(
        self,
        num_features,
        spatial_hidden,
        temporal_hidden,
        horizon
    ):
        super().__init__()

        self.kgcn = KGCN(
            in_features=num_features,
            hidden_dim=spatial_hidden
        )

        self.temporal = TemporalTCN(
            input_dim=spatial_hidden,
            hidden_dim=temporal_hidden
        )

        self.attention = ConstrainedAttention(
            feature_dim=temporal_hidden
        )

        self.predictor = PredictionHead(
            input_dim=temporal_hidden,
            horizon=horizon
        )

    def forward(self, X, A):
        """
        X: (B, T, N, F)
        A: (N, N)
        """
        H_spatial = self.kgcn(X, A)           # (B, T, N, spatial_hidden)
        H_temporal = self.temporal(H_spatial) # (B, N, temporal_hidden)
        H_attended = self.attention(H_temporal)
        Y_pred = self.predictor(H_attended)  # (B, H, N)

        return Y_pred
