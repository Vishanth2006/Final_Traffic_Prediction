import sys
import numpy as np
import pickle
import torch
from torch.utils.data import DataLoader, TensorDataset

from Model.full_model import TrafficForecastModel

GRAPH_NAME = sys.argv[1]
GRAPH_FILE = f"Multi-graph/{GRAPH_NAME}_graph/A_{GRAPH_NAME}_la.pkl"
MODEL_FILE = f"best_model_{GRAPH_NAME}.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPS = 1e-5

# Metrics
def MAE(p, y): return torch.mean(torch.abs(p - y))
def RMSE(p, y): return torch.sqrt(torch.mean((p - y) ** 2))
def MAPE(p, y): return torch.mean(torch.abs((p - y) / (y + EPS))) * 100

# Load data
X = torch.tensor(np.load("Processing/sliding window/X_windowed_la.npy"), dtype=torch.float32)
Y = torch.tensor(np.load("Processing/sliding window/Y_windowed_la.npy"), dtype=torch.float32)

num_samples = X.shape[0]
HORIZON = Y.shape[1]
val_end = int(0.85 * num_samples)

X_test, Y_test = X[val_end:], Y[val_end:]
test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=16, shuffle=False)

# Load graph
with open(GRAPH_FILE, "rb") as f:
    A = pickle.load(f)

A = torch.tensor(A, dtype=torch.float32).to(DEVICE)

# Load model
model = TrafficForecastModel(
    num_features=X.shape[-1],
    spatial_hidden=16,
    temporal_hidden=16,
    horizon=HORIZON
).to(DEVICE)

model.load_state_dict(torch.load(MODEL_FILE))
model.eval()

# Evaluation
mae, rmse, mape = [], [], []
horizon_mae = torch.zeros(HORIZON).to(DEVICE)

with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        preds = model(xb, A)

        mae.append(MAE(preds, yb))
        rmse.append(RMSE(preds, yb))
        mape.append(MAPE(preds, yb))

        for h in range(HORIZON):
            horizon_mae[h] += MAE(preds[:, h], yb[:, h])

horizon_mae /= len(test_loader)

print(f"\n📊 RESULTS FOR {GRAPH_NAME.upper()} GRAPH")
print(f"MAE  : {torch.mean(torch.stack(mae)).item():.4f}")
print(f"RMSE : {torch.mean(torch.stack(rmse)).item():.4f}")
print(f"MAPE : {torch.mean(torch.stack(mape)).item():.2f}%")

for h in range(HORIZON):
    print(f"t+{h+1} MAE: {horizon_mae[h].item():.4f}")
