import pandas as pd
import numpy as np
import pickle

# ----------------------------------
# STEP 1: Load normalized traffic data
# ----------------------------------
df = pd.read_csv("../../Processing/traffic_normalized_la.csv")

# ----------------------------------
# STEP 2: Identify sensor columns
# ----------------------------------
time_cols = ["timestamp", "hour_sin", "hour_cos", "day_sin", "day_cos", "is_weekend"]
sensor_cols = [c for c in df.columns if c not in time_cols]

traffic_data = df[sensor_cols].values  # shape: (T, N)

print("Traffic data shape:", traffic_data.shape)

# ----------------------------------
# STEP 3: Compute Pearson correlation
# ----------------------------------
# Correlation between sensors → transpose
corr_matrix = np.corrcoef(traffic_data.T)

# Replace NaNs (can happen if sensor has constant values)
corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

# ----------------------------------
# STEP 4: Threshold weak correlations
# ----------------------------------
CORR_THRESHOLD = 0.5

A_similarity = np.where(corr_matrix >= CORR_THRESHOLD, corr_matrix, 0.0)

# ----------------------------------
# STEP 5: Add self-loops
# ----------------------------------
np.fill_diagonal(A_similarity, 1.0)

# ----------------------------------
# STEP 6: Symmetric normalization
# ----------------------------------
degree = A_similarity.sum(axis=1)

degree_inv_sqrt = np.zeros_like(degree)
mask = degree > 0
degree_inv_sqrt[mask] = 1.0 / np.sqrt(degree[mask])

A_similarity_norm = (
    degree_inv_sqrt[:, None] * A_similarity * degree_inv_sqrt[None, :]
)

# ----------------------------------
# STEP 7: Save similarity graph
# ----------------------------------
with open("A_similarity_la.pkl", "wb") as f:
    pickle.dump(A_similarity_norm.astype(np.float32), f, protocol=pickle.HIGHEST_PROTOCOL)

print("✅ Graph-3 (Similarity graph) created successfully")
print("Shape:", A_similarity_norm.shape)
print("Value range:", A_similarity_norm.min(), "to", A_similarity_norm.max())
