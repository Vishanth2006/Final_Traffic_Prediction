import torch
import torch.nn as nn

# --------------------------------------------------
# Graph Convolution Layer
# --------------------------------------------------
class GraphConv(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, X, A):
        """
        X: (B, N, F)
        A: (N, N)
        """
        # Spatial aggregation
        AX = torch.matmul(A, X)        # (B, N, F)
        out = self.linear(AX)          # (B, N, out_features)
        return out


# --------------------------------------------------
# KGCN Module
# --------------------------------------------------
class KGCN(nn.Module):
    def __init__(self, in_features, hidden_dim, num_layers=2):
        super().__init__()

        self.layers = nn.ModuleList()
        self.layers.append(GraphConv(in_features, hidden_dim))

        for _ in range(num_layers - 1):
            self.layers.append(GraphConv(hidden_dim, hidden_dim))

        self.activation = nn.ReLU()

    def forward(self, X, A):
        """
        X: (B, T, N, F)
        A: (N, N)
        """
        B, T, N, F = X.shape
        spatial_outputs = []

        for t in range(T):
            H = X[:, t, :, :]          # (B, N, F)

            for layer in self.layers:
                H = self.activation(layer(H, A))

            spatial_outputs.append(H)

        # Stack back time dimension
        H_out = torch.stack(spatial_outputs, dim=1)
        # Shape: (B, T, N, hidden_dim)

        return H_out
