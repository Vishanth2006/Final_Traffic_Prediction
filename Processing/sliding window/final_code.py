import pandas as pd
import numpy as np

# ----------------------------------
# 1. Load normalized dataset
# ----------------------------------
df = pd.read_csv("traffic_normalized_bay.csv")

# ----------------------------------
# 2. Identify columns
# ----------------------------------
time_feature_cols = ["hour_sin", "hour_cos", "day_sin", "day_cos", "is_weekend"]
sensor_cols = [c for c in df.columns if c not in ["timestamp"] + time_feature_cols]

# ----------------------------------
# 3. Convert to numpy arrays
# ----------------------------------
traffic_data = df[sensor_cols].values            # (T_total, N)
time_features = df[time_feature_cols].values     # (T_total, 5)

T_total, N = traffic_data.shape
F = 1 + len(time_feature_cols)  # speed + time features

# ----------------------------------
# 4. Windowing parameters
# ----------------------------------
PAST_WINDOW = 12
FUTURE_HORIZONS = [1, 3, 6, 12]
MAX_H = max(FUTURE_HORIZONS)

# ----------------------------------
# 5. Create sliding windows
# ----------------------------------
X_list = []
Y_list = []

for t in range(PAST_WINDOW, T_total - MAX_H):
    # ----- Input window -----
    speed_window = traffic_data[t - PAST_WINDOW:t]          # (T, N)
    time_window = time_features[t - PAST_WINDOW:t]          # (T, 5)

    # Expand time features across sensors
    time_window_expanded = np.repeat(
        time_window[:, np.newaxis, :], N, axis=1
    )                                                        # (T, N, 5)

    # Combine speed + time features
    speed_window = speed_window[:, :, np.newaxis]           # (T, N, 1)
    X = np.concatenate([speed_window, time_window_expanded], axis=2)
    # Shape: (T, N, F)

    # ----- Output window -----
    Y = np.stack(
        [traffic_data[t + h] for h in FUTURE_HORIZONS],
        axis=0
    )                                                        # (H, N)

    X_list.append(X)
    Y_list.append(Y)

# ----------------------------------
# 6. Convert to numpy arrays
# ----------------------------------
X = np.array(X_list)   # (samples, T, N, F)
Y = np.array(Y_list)   # (samples, H, N)

print("X shape:", X.shape)
print("Y shape:", Y.shape)

# ----------------------------------
# 7. Save windowed data
# ----------------------------------
np.save("X_windowed_bay.npy", X)
np.save("Y_windowed_bay.npy", Y)

print("✅ Sequence windowing completed")
print("📁 Saved: X_windowed.npy, Y_windowed.npy")
