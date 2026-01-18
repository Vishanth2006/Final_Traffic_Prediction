import pickle
import numpy as np

# ----------------------------------
# STEP 1: Load pickle (Python2-safe)
# ----------------------------------
with open("../../Data/adj_mx_la.pkl", "rb") as f:
    sensor_ids, sensor_id_map, A_topology = pickle.load(f, encoding="latin1")

print("Loaded adjacency matrix shape:", A_topology.shape)

# ----------------------------------
# STEP 2: Ensure NumPy float32
# ----------------------------------
A_topology = np.array(A_topology, dtype=np.float32)

# ----------------------------------
# STEP 3: Binarize adjacency
# ----------------------------------
A_topology[A_topology > 0] = 1.0

# ----------------------------------
# STEP 4: Add self-loops
# ----------------------------------
np.fill_diagonal(A_topology, 1.0)

# ----------------------------------
# STEP 5: Symmetric normalization
# A_norm = D^{-1/2} A D^{-1/2}
# ----------------------------------
degree = A_topology.sum(axis=1)

degree_inv_sqrt = np.zeros_like(degree)
nonzero = degree > 0
degree_inv_sqrt[nonzero] = 1.0 / np.sqrt(degree[nonzero])

A_topology_norm = (
    degree_inv_sqrt[:, None] * A_topology * degree_inv_sqrt[None, :]
)

# ----------------------------------
# STEP 6: Save normalized topology graph
# ----------------------------------
with open("A_topology_la.pkl", "wb") as f:
    pickle.dump(A_topology_norm, f, protocol=pickle.HIGHEST_PROTOCOL)

print("✅ Graph-2 (Topology graph) created successfully")
