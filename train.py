import sys
import numpy as np
import pickle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from Model.full_model import TrafficForecastModel

# --------------------------------------------------
# Read graph name
# --------------------------------------------------
GRAPH_NAME = sys.argv[1]   # e.g. distance / topology / similarity / fused
GRAPH_FILE = f"Multi-graph/{GRAPH_NAME}_graph/A_{GRAPH_NAME}_la.pkl"
MODEL_FILE = f"best_model_{GRAPH_NAME}.pt"

# --------------------------------------------------
# Configuration
# --------------------------------------------------
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001
SPATIAL_HIDDEN = 16
TEMPORAL_HIDDEN = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------
# Load data
# --------------------------------------------------
X = torch.tensor(np.load("Processing/sliding window/X_windowed_la.npy"), dtype=torch.float32)
Y = torch.tensor(np.load("Processing/sliding window/Y_windowed_la.npy"), dtype=torch.float32)

num_samples = X.shape[0]
HORIZON = Y.shape[1]

# --------------------------------------------------
# Time-based split
# --------------------------------------------------
train_end = int(0.7 * num_samples)
val_end   = int(0.85 * num_samples)

print("X:", X.shape)
print("Y:", Y.shape)
print(f"Horizon: {HORIZON}")
print(f"Total samples: {num_samples}")
print(f"Training samples: {train_end}")
print(f"Validation samples: {val_end - train_end}")


X_train, Y_train = X[:train_end], Y[:train_end]
X_val,   Y_val   = X[train_end:val_end], Y[train_end:val_end]

train_loader = DataLoader(
    TensorDataset(X_train, Y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    TensorDataset(X_val, Y_val),
    batch_size=BATCH_SIZE,
    shuffle=False
)

# --------------------------------------------------
# Load graph
# --------------------------------------------------
with open(GRAPH_FILE, "rb") as f:
    A = pickle.load(f)

A = torch.tensor(A, dtype=torch.float32).to(DEVICE)

# --------------------------------------------------
# Create model
# --------------------------------------------------
model = TrafficForecastModel(
    num_features=X.shape[-1],
    spatial_hidden=SPATIAL_HIDDEN,
    temporal_hidden=TEMPORAL_HIDDEN,
    horizon=HORIZON
).to(DEVICE)

criterion = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --------------------------------------------------
# Training
# --------------------------------------------------
best_val = float("inf")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(xb, A), yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            val_loss += criterion(model(xb, A), yb).item()

    val_loss /= len(val_loader)

    print(f"[{GRAPH_NAME}] Epoch {epoch+1} | Train {train_loss:.4f} | Val {val_loss:.4f}")

    if val_loss < best_val:
        best_val = val_loss
        torch.save(model.state_dict(), MODEL_FILE)

print(f"✅ Training finished for {GRAPH_NAME}")
