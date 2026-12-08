import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
OUT = RESULTS_DIR / "additional_analysis"
FIGURES_DIR = REPO_ROOT / "figures" / "additional_analysis"
OUT.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
p = pd.read_csv(RESULTS_DIR / "profiles.csv")
z = pd.read_csv(RESULTS_DIR / "profiles_normalized.csv")
strategies = ["direct", "cot", "structured"]
labels = ["Direct", "CoT", "Structured"]
groups = {"R1": 280, "R2": 270, "R3": 280,
          "R4a": 20, "R4b": 20, "L1": 1, "L3": 1}
meta = ["question_id", "strategy", "task"]
assert p.shape == z.shape == (600, 875)
assert p.columns.equals(z.columns)
assert p[meta].equals(z[meta])
assert not p.duplicated(meta[:2]).any()
assert p.groupby("question_id").strategy.nunique().eq(3).all()

cols = {g: [c for c in p if c.startswith(g + "_")] for g in groups}
for g, n in groups.items():
    assert len(cols[g]) == n
    x = p[cols[g]].to_numpy()
    y = z[cols[g]].to_numpy()
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.allclose(y, (x-x.mean(0))/x.std(0)/np.sqrt(n))

# 1. Raw mean profiles; equal weight per inference.
means = pd.DataFrame({
    g: p.groupby("strategy")[cols[g]].mean().mean(axis=1)
    for g in groups
}).loc[strategies]
means.to_csv(OUT / "strategy_feature_means.csv")
p.groupby("strategy")[p.columns[3:].tolist()].mean().loc[strategies].to_csv(
    OUT / "strategy_mean_profiles.csv")

# Shared color scale per feature; three strategies in a single heatmap.
for g in list(groups)[:5]:
    a = [p.loc[p.strategy == s, cols[g]].mean().to_numpy().reshape(-1, 10)
         for s in strategies]
    gap = np.full((a[0].shape[0], 1), np.nan)
    grid = np.concatenate([a[0], gap, a[1], gap, a[2]], axis=1)
    fig, ax = plt.subplots(figsize=(9, 5 if g in ["R1", "R2", "R3"] else 3))
    im = ax.imshow(grid, aspect="auto", origin="lower", interpolation="nearest")
    ax.set_xticks(np.r_[np.arange(10), np.arange(11, 21), np.arange(22, 32)])
    ax.set_xticklabels(list(range(1, 11))*3, fontsize=8)
    ax.set_xlabel("Relative decoding segment (1-10)")
    ax.set_title(f"{g}: mean internal computation profiles")
    if g in ["R4a", "R4b"]:
        ax.set_yticks([0, 1], ["1 to 14", "14 to 28"])
        ax.set_ylabel("Layer pair")
    else:
        rows = [0, 6, 13, 20, a[0].shape[0]-1]
        ax.set_yticks(rows, [f"{r+1}-{r+2}" if g == "R2" else str(r+1) for r in rows])
        ax.set_ylabel("Adjacent layer pair" if g == "R2" else "Layer")
    for k, label in enumerate(labels):
        ax.text(4.5+11*k, 1.015, label, ha="center", va="bottom",
                transform=ax.get_xaxis_transform(), fontsize=10)
    fig.colorbar(im, ax=ax, label=g)
    ax.title.set_y(1.10)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"mean_profile_{g}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

# Logits: response-level values; separate scales and figures.
for g in ["L1", "L3"]:
    plt.figure(figsize=(5.5, 4))
    plt.boxplot([p.loc[p.strategy == s, cols[g][0]].to_numpy()
                 for s in strategies])
    plt.xticks([1, 2, 3], labels)
    plt.ylabel(g)
    plt.title("Final-answer " + ("logit" if g == "L1" else "logit margin"))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"distribution_{g}.png", dpi=300)
    plt.close()

# 2. Feature-group distances. Intra vs inter on different questions.
i, j = np.triu_indices(len(z), 1)
s = z.strategy.to_numpy()
q = z.question_id.to_numpy()
same_s = s[i] == s[j]
same_q = q[i] == q[j]
intra = same_s
inter_diff = ~same_s & ~same_q
inter_same = ~same_s & same_q

def overlap(a, b, width):
    bins = np.arange(0, max(a.max(), b.max()) + width, width)
    return np.minimum(np.histogram(a, bins)[0]/len(a),
                      np.histogram(b, bins)[0]/len(b)).sum()

rows = []
for g in groups:
    d = pdist(z[cols[g]])
    a, b, c = d[intra], d[inter_diff], d[inter_same]
    rows.append(dict(feature=g, intra_mean=a.mean(),
                     inter_different_mean=b.mean(), inter_same_mean=c.mean(),
                     relative_gap_pct=100*(b.mean()/a.mean()-1),
                     overlap=overlap(a,b,0.05),
                     overlap_bin_0025=overlap(a,b,0.025),
                     overlap_bin_01=overlap(a,b,0.1),
                     squared_distance_gap=np.mean(b*b)-np.mean(a*a)))
gstats = pd.DataFrame(rows)
gstats["squared_gap_share_pct"] = 100*gstats.squared_distance_gap/gstats.squared_distance_gap.sum()
gstats.to_csv(OUT / "feature_group_distances.csv", index=False)

plt.figure(figsize=(7, 4))
plt.bar(gstats.feature, gstats.relative_gap_pct)
plt.ylabel("Relative increase in mean distance (%)")
plt.xlabel("Feature group")
plt.title("Inter vs intra (different questions)")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "feature_group_gap.png", dpi=300)
plt.close()

# 3. Strategy pairs; matched questions first.
D = pdist(z[p.columns[3:]])
rows = []
plt.figure(figsize=(7, 4.5))
for a, b in combinations(strategies, 2):
    m = ((s[i]==a)&(s[j]==b))|((s[i]==b)&(s[j]==a))
    for kind, mask in [("same",m&same_q), ("different",m&~same_q)]:
        d = D[mask]
        rows.append(dict(strategy_a=a,strategy_b=b,question=kind,
                         count=len(d),mean=d.mean(),median=np.median(d),
                         std=d.std(ddof=1),minimum=d.min(),maximum=d.max()))
        if kind == "same":
            plt.step(np.sort(d), np.arange(1,len(d)+1)/len(d),
                     where="post",label=f"{labels[strategies.index(a)]} - {labels[strategies.index(b)]}")
plt.xlabel("Euclidean distance")
plt.ylabel("Empirical CDF")
plt.title("Strategy pairs on the same question")
plt.legend()
plt.grid(alpha=.3)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "strategy_pairs_ecdf.png", dpi=300)
plt.close()
pd.DataFrame(rows).to_csv(OUT / "strategy_pair_distances.csv",index=False)

pd.DataFrame([dict(strategy=a,count=int((intra&(s[i]==a)).sum()),
                   mean=D[intra&(s[i]==a)].mean())
              for a in strategies]).to_csv(OUT / "intra_by_strategy.csv",index=False)

# Sensitivity: remove redundant R4a, or answer logits.
rows = []
for name, exclude in [("all", []), ("without_R4a", ["R4a"]),
                      ("residual_only", ["L1","L3"]),
                      ("residual_without_R4a", ["R4a","L1","L3"])]:
    d = pdist(z[[c for g in groups if g not in exclude for c in cols[g]]])
    a,b,c = d[intra],d[inter_diff],d[inter_same]
    row = dict(profile=name,intra_mean=a.mean(),inter_different_mean=b.mean(),
               inter_same_mean=c.mean(),relative_gap_pct=100*(b.mean()/a.mean()-1),
               overlap=overlap(a,b,0.2))
    for u,v in combinations(strategies,2):
        m = ((s[i]==u)&(s[j]==v))|((s[i]==v)&(s[j]==u))
        row[f"{u}_{v}_same_mean"] = d[m&same_q].mean()
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "sensitivity.csv",index=False)
print("Completed:", OUT)
