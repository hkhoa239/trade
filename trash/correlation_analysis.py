"""
Correlation analysis for alpha signals (pos_0 … pos_N)
=======================================================
Paste the cells below into test_gp.ipynb (after the cell that runs dc_gp_alpha
and stores the result in `r`).

Requirements
------------
    pip install seaborn  # if not already present
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── CELL 1: Build the alpha-signal DataFrame ────────────────────────────────────
# `r` is the Pareto-front result returned by dc_gp_alpha().
# Each row has an 'alpha' column with a per-bar list of +1 / -1 values.

alpha_df = pd.DataFrame(
    {f"pos_{i}": r["alpha"].values[i] for i in range(len(r))}
)

print(f"Shape: {alpha_df.shape}   (rows=bars, columns=pareto solutions)")
alpha_df.head()


# ── CELL 2: Pearson correlation heat-map ────────────────────────────────────────
pearson_corr = alpha_df.corr(method="pearson")

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(pearson_corr, dtype=bool))   # hide upper triangle
cmap = sns.diverging_palette(220, 10, as_cmap=True)

sns.heatmap(
    pearson_corr,
    mask=mask,
    annot=True, fmt=".2f",
    cmap=cmap, center=0,
    vmin=-1, vmax=1,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("Pearson Correlation – Alpha Signals", fontsize=13, pad=14)
plt.tight_layout()
plt.show()

print("\nPearson correlation matrix:")
display(pearson_corr)


# ── CELL 3: Spearman rank correlation heat-map ───────────────────────────────────
# Preferred for ordinal (+1 / -1) signals.

spearman_corr = alpha_df.corr(method="spearman")

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(spearman_corr, dtype=bool))

sns.heatmap(
    spearman_corr,
    mask=mask,
    annot=True, fmt=".2f",
    cmap=cmap, center=0,
    vmin=-1, vmax=1,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("Spearman Rank Correlation – Alpha Signals", fontsize=13, pad=14)
plt.tight_layout()
plt.show()

print("\nSpearman correlation matrix:")
display(spearman_corr)


# ── CELL 4: Agreement-rate matrix ───────────────────────────────────────────────
# For binary signals: fraction of bars where two signals give the SAME direction.
# 1.0 = identical signals, 0.5 = independent, 0.0 = perfectly opposite.

agreement = pd.DataFrame(
    index=alpha_df.columns, columns=alpha_df.columns, dtype=float
)
for c1 in alpha_df.columns:
    for c2 in alpha_df.columns:
        agreement.loc[c1, c2] = (alpha_df[c1] == alpha_df[c2]).mean()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(agreement, dtype=bool))

sns.heatmap(
    agreement.astype(float),
    mask=mask,
    annot=True, fmt=".2f",
    cmap="Blues",
    vmin=0, vmax=1,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("Signal Agreement Rate – Alpha Signals", fontsize=13, pad=14)
plt.tight_layout()
plt.show()

print("\nAgreement-rate matrix (lower triangle):")
display(agreement)


# ── CELL 5: Per-signal statistics ───────────────────────────────────────────────
stats = pd.DataFrame(
    {
        "long_%":  (alpha_df ==  1).mean() * 100,
        "short_%": (alpha_df == -1).mean() * 100,
        "mean":    alpha_df.mean(),
        "std":     alpha_df.std(),
    }
)
print("Per-signal statistics:")
display(stats)

# Optional bar chart of long / short percentages
fig, ax = plt.subplots(figsize=(max(6, len(alpha_df.columns) * 0.9), 4))
stats[["long_%", "short_%"]].plot(
    kind="bar", ax=ax, color=["steelblue", "tomato"],
    edgecolor="white", width=0.7,
)
ax.axhline(50, color="k", linestyle="--", linewidth=0.8, alpha=0.5)
ax.set_ylim(0, 110)
ax.set_ylabel("% of bars")
ax.set_title("Long vs Short percentage per alpha signal")
ax.legend(loc="upper right")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
