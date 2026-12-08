from pathlib import Path

import pandas as pd
import numpy as np
from scipy.spatial.distance import pdist, squareform

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DISTANCE_PATH = RESULTS_DIR / "distance_matrix.csv"

df = pd.read_csv(RESULTS_DIR / "profiles_normalized.csv")

X = df.iloc[:, 3:].to_numpy()

ids = (
    df["question_id"] + "_" + df["strategy"]
).tolist()

# Euclidean distance
D = squareform(pdist(X, metric="euclidean"))

assert D.shape == (600, 600)
assert np.allclose(D, D.T)
assert np.allclose(np.diag(D), 0)

matrix = pd.DataFrame(D, index=ids, columns=ids)
matrix.to_csv(DISTANCE_PATH)

print("Matrix shape:", D.shape)
print("Unique pairs:", 600 * 599 // 2)
print("Saved:", DISTANCE_PATH)
