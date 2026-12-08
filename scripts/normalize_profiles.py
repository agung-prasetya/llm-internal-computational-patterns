from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
NORMALIZED_PATH = RESULTS_DIR / "profiles_normalized.csv"

df = pd.read_csv(RESULTS_DIR / "profiles.csv")

metadata = ["question_id", "strategy", "task"]
groups = ["R1", "R2", "R3", "R4a", "R4b", "L1", "L3"]

result = df[metadata].copy()

for group in groups:

    cols = [
        c for c in df.columns
        if c.startswith(group + "_")
    ]

    x = df[cols].to_numpy(dtype=np.float64)

    mean = x.mean(axis=0)
    std = x.std(axis=0)

    assert np.all(std > 0)

    # Z-score normalization
    z = (x - mean) / std

    # Feature group weighting
    z = z / np.sqrt(len(cols))

    result = pd.concat(
        [result, pd.DataFrame(z, columns=cols)],
        axis=1
    )

    print(f"{group}: {len(cols)} dimensions")

assert result.shape == (600, 875)
assert np.isfinite(result.iloc[:, 3:].to_numpy()).all()

result.to_csv(NORMALIZED_PATH, index=False)

print("Completed:", result.shape)
print("Saved:", NORMALIZED_PATH)
