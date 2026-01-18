import numpy as np
import matplotlib.pyplot as plt

X = np.load("X_windowed_la.npy")

sensor_idx = 0  # change if needed

plt.plot(X[0, :, sensor_idx, 0])  # 0 = traffic speed
plt.title(f"Sensor {sensor_idx} - Past Window Speed")
plt.xlabel("Time step")
plt.ylabel("Normalized Speed")
plt.show()

print("Type:", type(X))
print("Shape:", X.shape)
print("Dtype:", X.dtype)
print("Min:", X.min())
print("Max:", X.max())
