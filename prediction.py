import os
import random
import numpy as np
import pandas as pd
import pickle
import torch

from Model.full_model import TrafficForecastModel

# ==================================================
# 0. FORCE DETERMINISM
# ==================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ==================================================
# CONFIGURATION (MUST MATCH TRAINING)
# ==================================================
CSV_PATH   = "Processing/feature_la.csv"          # real (unnormalized)
STATS_PATH = "Processing/sensor_stats_la.pkl"     # per-sensor mean/std
MODEL_PATH = "best_model_fused.pt"
ADJ_PATH   = "Multi-graph/fused_graph/A_fused_la.pkl"

PAST_STEPS   = 12
HORIZON      = 4
NUM_FEATURES = 6

REAL_SENSOR_ID = "717447"

SPATIAL_HIDDEN  = 16
TEMPORAL_HIDDEN = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==================================================
# LOAD CSV
# ==================================================
df = pd.read_csv(CSV_PATH)
df["timestamp"] = pd.to_datetime(df["timestamp"])

time_features = ["hour_sin", "hour_cos", "day_sin", "day_cos", "is_weekend"]

# ==================================================
# LOAD NORMALIZATION STATS
# ==================================================
with open(STATS_PATH, "rb") as f:
    stats = pickle.load(f)

sensor_mean = stats["mean"]
sensor_std  = stats["std"]
sensor_cols = stats["sensor_cols"]

NUM_SENSORS = len(sensor_cols)

# ==================================================
# MAP SENSOR ID → INDEX
# ==================================================
if REAL_SENSOR_ID not in sensor_cols:
    raise ValueError(f"Sensor {REAL_SENSOR_ID} not found")

sensor_index = sensor_cols.index(REAL_SENSOR_ID)

# ==================================================
# SELECT INPUT & OUTPUT WINDOWS
# ==================================================
start_idx = 0
end_idx = start_idx + PAST_STEPS

df_in = df.iloc[start_idx:end_idx]
df_out = df.iloc[end_idx:end_idx + HORIZON]

input_timestamps = df_in["timestamp"].values
pred_timestamps = df_out["timestamp"].values

# ==================================================
# BUILD INPUT TENSOR (NORMALIZED)
# ==================================================
x_window = np.zeros((PAST_STEPS, NUM_SENSORS, NUM_FEATURES), dtype=np.float32)

for t in range(PAST_STEPS):
    raw_speed = df_in.iloc[t][sensor_cols]
    norm_speed = (raw_speed - sensor_mean) / sensor_std
    time_feat = df_in.iloc[t][time_features].values.astype(np.float32)

    x_window[t, :, 0] = norm_speed.values
    x_window[t, :, 1:] = time_feat

x_input = torch.tensor(x_window).unsqueeze(0).to(DEVICE)

# ==================================================
# LOAD ADJACENCY
# ==================================================
with open(ADJ_PATH, "rb") as f:
    A = pickle.load(f)

A = torch.tensor(A, dtype=torch.float32).to(DEVICE)

# ==================================================
# LOAD MODEL
# ==================================================
model = TrafficForecastModel(
    num_features=NUM_FEATURES,
    spatial_hidden=SPATIAL_HIDDEN,
    temporal_hidden=TEMPORAL_HIDDEN,
    horizon=HORIZON
).to(DEVICE)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ==================================================
# RUN PREDICTION
# ==================================================
with torch.no_grad():
    y_pred_norm = model(x_input, A)

# ==================================================
# INVERSE NORMALIZATION
# ==================================================
pred_norm = y_pred_norm[0, :, sensor_index].cpu().numpy()

mean_s = sensor_mean[REAL_SENSOR_ID]
std_s  = sensor_std[REAL_SENSOR_ID]

pred_real = pred_norm * std_s + mean_s
true_real = df_out[REAL_SENSOR_ID].values

# ==================================================
# PRINT INPUT WINDOW (SENSOR-SPECIFIC)
# ==================================================
print(f"\n🕒 INPUT WINDOW — SENSOR {REAL_SENSOR_ID}")
for i in range(PAST_STEPS):
    ts = df_in.iloc[i]["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
    speed = df_in.iloc[i][REAL_SENSOR_ID]
    print(f"{ts}  →  {speed:.2f}")

# ==================================================
# PRINT PREDICTIONS
# ==================================================
print("\n📈 PREDICTED SPEED (REAL VALUES)")
for i in range(HORIZON):
    ts = df_out.iloc[i]["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
    print(f"{ts}  →  {pred_real[i]:.2f}")

# ==================================================
# PRINT TRUE VALUES
# ==================================================
print("\n📊 TRUE SPEED FROM DATASET (SANITY CHECK)")
for i in range(HORIZON):
    ts = df_out.iloc[i]["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
    print(f"{ts}  →  {true_real[i]:.2f}")
