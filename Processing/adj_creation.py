import numpy as np
import pandas as pd
import pickle

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
DISTANCE_CSV = "../Data/distances_la_2012.csv"
NUM_SENSORS = 207
DIST_THRESHOLD = 3000  # meters (standard for LA)

# --------------------------------------------------
# LOAD DISTANCE DATA
# --------------------------------------------------
df = pd.read_csv(DISTANCE_CSV)

# Expect columns: from, to, distance
# Rename if needed
df.columns = ["from", "to", "distance"]

# --------------------------------------------------
# INIT BASE ADJ MATRIX
# --------------------------------------------------
adj = np.zeros((NUM_SENSORS, NUM_SENSORS), dtype=np.float32)

# --------------------------------------------------
# FILL ADJ MATRIX USING THRESHOLD
# --------------------------------------------------
for _, row in df.iterrows():
    i = int(row["from"])
    j = int(row["to"])
    d = row["distance"]

    if d <= DIST_THRESHOLD:
        adj[i, j] = 1.0
        adj[j, i] = 1.0   # ensure symmetry

# --------------------------------------------------
# ADD SELF-LOOPS
# --------------------------------------------------
np.fill_diagonal(adj, 1.0)

# --------------------------------------------------
# SAVE BASE ADJ MATRIX
# --------------------------------------------------
with open("adj_mx_la.pkl", "wb") as f:
    pickle.dump(adj, f)

print("✅ Base adjacency matrix created")
print("Shape:", adj.shape)
print("Non-zero connections:", np.count_nonzero(adj))
