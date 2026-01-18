import numpy as np
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------
# Load data
# -----------------------------
X = np.load("../../Processing/sliding window/X_windowed_la.npy")   # (samples, T, N, F)
Y = np.load("../../Processing/sliding window/Y_windowed_la.npy")   # (samples, H, N)

# Use only first horizon for sanity check
Y = Y[:, 0, :]                  # (samples, N)

# Convert to torch
X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32)

print("X shape:", X.shape)
print("Y shape:", Y.shape)

# -----------------------------
# Load graph
# -----------------------------
with open("../../Multi-graph/distance_graph/A_distance_la.pkl", "rb") as f:
    A = pickle.load(f)

A = torch.tensor(A, dtype=torch.float32)  # (N, N)

# -----------------------------
# Dataset & Loader
# -----------------------------
dataset = TensorDataset(X, Y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# -----------------------------
# Simple GCN layer
# -----------------------------
class SimpleGCN(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, X, A):
        # X: (B, N, F)
        AX = torch.matmul(A, X)          # (B, N, F)
        return self.linear(AX)            # (B, N, out)

# -----------------------------
# Sanity Check Model
# -----------------------------
class SanityModel(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.gcn = SimpleGCN(num_features, 1)

    def forward(self, X, A):
        # X: (B, T, N, F)
        X = X.mean(dim=1)                 # (B, N, F)
        out = self.gcn(X, A)              # (B, N, 1)
        return out.squeeze(-1)            # (B, N)

# -----------------------------
# Initialize model
# -----------------------------
F = X.shape[-1]
model = SanityModel(F)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.L1Loss()  # MAE

# -----------------------------
# Training loop
# -----------------------------
EPOCHS = 5

for epoch in range(EPOCHS):
    total_loss = 0
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb, A)
        loss = loss_fn(pred, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss / len(loader):.4f}")

print("✅ Sanity check training completed")
