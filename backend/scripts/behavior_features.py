import pandas as pd, numpy as np

df = pd.read_csv("../behavioral_raw/behavior.csv")

groups = df.groupby("segId")

features = []

for _, g in groups:
    x,y,z = g["accX"], g["accY"], g["accZ"]

    f = [
        x.mean(), x.std(),
        y.mean(), y.std(),
        z.mean(), z.std(),
        np.sqrt(x**2+y**2+z**2).mean()
    ]

    features.append(f)

features = np.array(features)

np.save("../behavior_features.npy", features)

print("Behavior:", features.shape)