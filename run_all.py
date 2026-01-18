import os

graphs = ["fused", "topology", "distance", "similarity"]

for g in graphs:
    print(f"\n🚀 TRAINING WITH {g.upper()} GRAPH")
    os.system(f"python train.py {g}")

    print(f"\n📈 EVALUATING {g.upper()} GRAPH")
    os.system(f"python evaluate.py {g}")
