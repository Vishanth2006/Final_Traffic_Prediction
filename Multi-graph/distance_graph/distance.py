import pandas as pd
import numpy as np
import pickle

# ----------------------------------
# Load canonical sensor list
# ----------------------------------
with open("../../Data/adj_mx_la.pkl", "rb") as f:
    sensor_ids, _, _ = pickle.load(f, encoding="latin1")

sensor_ids = [int(s) for s in sensor_ids]
sensor_to_idx = {sid: i for i, sid in enumerate(sensor_ids)}
N = len(sensor_ids)

# ----------------------------------
# Initialize distance adjacency
# ----------------------------------
A_distance = np.zeros((N, N), dtype=np.float32)

# ----------------------------------
# Load distance CSV
# ----------------------------------
df = pd.read_csv("../../Data/distances_la_2012.csv")

sigma = df["cost"].std()

for _, row in df.iterrows():
    i_id = int(row["from"])
    j_id = int(row["to"])
    d = row["cost"]

    # Keep only canonical sensors
    if i_id in sensor_to_idx and j_id in sensor_to_idx and d > 0:
        i = sensor_to_idx[i_id]
        j = sensor_to_idx[j_id]
        A_distance[i, j] = np.exp(-(d ** 2) / (sigma ** 2))

# ----------------------------------
# Self-loops + symmetry
# ----------------------------------
np.fill_diagonal(A_distance, 1.0)
A_distance = np.maximum(A_distance, A_distance.T)

# ----------------------------------
# Save corrected distance graph
# ----------------------------------
with open("A_distance_la.pkl", "wb") as f:
    pickle.dump(A_distance, f, protocol=pickle.HIGHEST_PROTOCOL)

print("✅ Distance graph rebuilt")
print("Distance graph shape:", A_distance.shape)
