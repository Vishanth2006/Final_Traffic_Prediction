import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------
# Temporal Convolution Block
# --------------------------------------------------
class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()

        padding = (kernel_size - 1) * dilation

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation
        )

        self.relu = nn.ReLU()
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels else None
        )

    def forward(self, x):
        """
        x: (B*N, C, T)
        """
        out = self.relu(self.conv1(x))
        out = self.relu(self.conv2(out))

        # Crop to maintain causality
        out = out[:, :, :x.size(2)]

        res = x if self.downsample is None else self.downsample(x)
        return out + res


# --------------------------------------------------
# Temporal TCN Module
# --------------------------------------------------
class TemporalTCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3, num_layers=3):
        super().__init__()

        layers = []
        for i in range(num_layers):
            dilation = 2 ** i
            in_dim = input_dim if i == 0 else hidden_dim
            layers.append(
                TemporalBlock(in_dim, hidden_dim, kernel_size, dilation)
            )

        self.network = nn.Sequential(*layers)

    def forward(self, H):
        """
        H: (B, T, N, F)
        """
        B, T, N, F = H.shape

        # Reshape for temporal convolution
        H = H.permute(0, 2, 3, 1)      # (B, N, F, T)
        H = H.reshape(B * N, F, T)     # (B*N, F, T)

        out = self.network(H)          # (B*N, hidden, T)

        # Take last time step
        out = out[:, :, -1]            # (B*N, hidden)

        # Restore dimensions
        out = out.view(B, N, -1)       # (B, N, hidden)

        return out
