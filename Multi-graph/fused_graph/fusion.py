import pickle
import numpy as np

# ----------------------------------
# STEP 1: Load all adjacency matrices
# ----------------------------------
with open("../distance_graph/A_distance_la.pkl", "rb") as f:
    A_dist = pickle.load(f)

with open("../topology_graph/A_topology_la.pkl", "rb") as f:
    A_topo = pickle.load(f)

with open("../similarity_graph/A_similarity_la.pkl", "rb") as f:
    A_sim = pickle.load(f)

# ----------------------------------
# STEP 2: Sanity checks
# ----------------------------------
print("Distance graph shape   :", A_dist.shape)
print("Topology graph shape   :", A_topo.shape)
print("Similarity graph shape :", A_sim.shape)

assert A_dist.shape == A_topo.shape == A_sim.shape, \
    "❌ Adjacency matrices are not aligned"

# Ensure float32
A_dist = A_dist.astype(np.float32)
A_topo = A_topo.astype(np.float32)
A_sim  = A_sim.astype(np.float32)

# ----------------------------------
# STEP 3: Weighted graph fusion
# ----------------------------------
alpha = 0.3   # distance weight
beta  = 0.4   # topology weight
gamma = 0.3   # similarity weight

A_fused = alpha * A_dist + beta * A_topo + gamma * A_sim

# ----------------------------------
# STEP 4: Re-normalize fused adjacency
# ----------------------------------
degree = A_fused.sum(axis=1)

degree_inv_sqrt = np.zeros_like(degree)
mask = degree > 0
degree_inv_sqrt[mask] = 1.0 / np.sqrt(degree[mask])

A_fused_norm = (
    degree_inv_sqrt[:, None] * A_fused * degree_inv_sqrt[None, :]
)

# ----------------------------------
# STEP 5: Save fused graph
# ----------------------------------
with open("A_fused_la.pkl", "wb") as f:
    pickle.dump(
        A_fused_norm.astype(np.float32),
        f,
        protocol=pickle.HIGHEST_PROTOCOL
    )

print("✅ Graph fusion completed successfully")
print("Fused graph shape:", A_fused_norm.shape)
print("Value range:", A_fused_norm.min(), "to", A_fused_norm.max())
