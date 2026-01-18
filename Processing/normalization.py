import pandas as pd
import numpy as np
import pickle

# ----------------------------------
# 1. Load dataset
# ----------------------------------
df = pd.read_csv("feature_la.csv")

# ----------------------------------
# 2. Identify column groups
# ----------------------------------
time_cols = [
    "timestamp",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_weekend"
]

sensor_cols = [col for col in df.columns if col not in time_cols]

# ----------------------------------
# 3. Missing / zero value handling
# ----------------------------------
# Replace 0.0 with NaN ONLY for sensor data
df[sensor_cols] = df[sensor_cols].replace(0.0, np.nan)

# Forward fill then backward fill
df[sensor_cols] = df[sensor_cols].ffill()
df[sensor_cols] = df[sensor_cols].bfill()

# Sanity check
missing_count = df[sensor_cols].isna().sum().sum()
print(f"Remaining missing values in sensor data: {missing_count}")

# ----------------------------------
# 4. Normalize traffic speed (Z-score)
# ----------------------------------
sensor_mean = df[sensor_cols].mean()
sensor_std = df[sensor_cols].std()

# ----------------------------------
# 4.5 Save normalization statistics
# ----------------------------------
with open("sensor_stats_la.pkl", "wb") as f:
    pickle.dump(
        {
            "mean": sensor_mean,
            "std": sensor_std,
            "sensor_cols": sensor_cols
        },
        f
    )

print("📦 Saved per-sensor normalization statistics")

df[sensor_cols] = (df[sensor_cols] - sensor_mean) / sensor_std

# ----------------------------------
# 5. Save final dataset
# ----------------------------------
df.to_csv("traffic_normalized_la.csv", index=False)

print("✅ Missing values handled + traffic speed normalized")
print("📁 Output file: traffic_cleaned_normalized.csv")
