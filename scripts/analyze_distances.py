from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"

df = pd.read_csv(RESULTS_DIR / "profiles_normalized.csv")
D = pd.read_csv(RESULTS_DIR / "distance_matrix.csv", index_col=0)

ids = (df["question_id"] + "_" + df["strategy"]).tolist()

assert ids == D.index.tolist()
assert ids == D.columns.tolist()

D = D.to_numpy()

strategy = df["strategy"].to_numpy()
question = df["question_id"].to_numpy()

# Mengambil pasangan unik
i, j = np.triu_indices(len(df), k=1)
distances = D[i, j]

same_strategy = strategy[i] == strategy[j]
same_question = question[i] == question[j]

groups = {
    "Intra": distances[same_strategy],
    "Inter": distances[~same_strategy],
    "Inter_same_question": distances[
        ~same_strategy & same_question
    ],
    "Inter_different_question": distances[
        ~same_strategy & ~same_question
    ]
}

# Statistik deskriptif
stats = pd.DataFrame({
    name: pd.Series(values).describe()
    for name, values in groups.items()
}).T

stats.to_csv(RESULTS_DIR / "distance_statistics.csv")
print(stats)

# ECDF
plt.figure(figsize=(8, 5))

for name, values in groups.items():
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)

    plt.step(x, y, where="post", label=name)

plt.xlabel("Euclidean distance")
plt.ylabel("Empirical CDF")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
plt.savefig(FIGURES_DIR / "distance_ecdf.png", dpi=300)
plt.close()

# Overlap coefficient
# Menggunakan bin histogram yang sama
bin_width = 0.2

bins = np.arange(
    0,
    distances.max() + bin_width,
    bin_width
)

def overlap(a, b):
    ha = np.histogram(a, bins=bins)[0] / len(a)
    hb = np.histogram(b, bins=bins)[0] / len(b)

    return np.minimum(ha, hb).sum()

results = []

for name in groups:
    if name == "Intra":
        continue

    ovl = overlap(groups["Intra"], groups[name])

    results.append({
        "comparison": f"Intra vs {name}",
        "overlap_coefficient": ovl
    })

ovl_df = pd.DataFrame(results)
ovl_df.to_csv(RESULTS_DIR / "overlap_coefficient.csv", index=False)

print("\nOverlap coefficient:")
print(ovl_df)

print("\nCompleted")
