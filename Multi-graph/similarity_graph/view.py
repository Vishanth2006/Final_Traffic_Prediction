import pickle
import numpy as np

with open("A_similarity_la.pkl", "rb") as f:
    A_distance = pickle.load(f)

print("Type:", type(A_distance))
print("Shape:", A_distance.shape)
print("Min value:", A_distance.min())
print("Max value:", A_distance.max())



with open("A_similarity_la.pkl", "rb") as f:
    arr = pickle.load(f)

print(arr.shape)
print(arr[:5])
