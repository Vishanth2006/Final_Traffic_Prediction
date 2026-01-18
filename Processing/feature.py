import pandas as pd
import numpy as np

# -----------------------------
# 1. Load the dataset
# -----------------------------
df = pd.read_csv("../Data/METR-LA.csv")

# Rename first column to 'timestamp' if not already
df.rename(columns={df.columns[0]: "timestamp"}, inplace=True)

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# -----------------------------
# 2. Extract time features
# -----------------------------
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek  # 0=Mon, 6=Sun

# Weekend flag
df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

# -----------------------------
# 3. Cyclical encoding
# -----------------------------
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

# -----------------------------
# 4. Drop raw hour/day columns
# -----------------------------
df.drop(columns=["hour", "day_of_week"], inplace=True)

# -----------------------------
# 5. Reorder columns
# -----------------------------
time_feature_cols = [
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend"
]

# Remaining sensor columns
sensor_cols = [col for col in df.columns if col not in ["timestamp"] + time_feature_cols]

# Final column order
new_column_order = ["timestamp"] + time_feature_cols + sensor_cols
df = df[new_column_order]

# -----------------------------
# 6. Save the updated dataset
# -----------------------------
df.to_csv("feature_la.csv", index=False)

print("✅ Time features added and reordered successfully!")
