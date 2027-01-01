"""Batted-ball profiles and BABIP, section 6.3 of plan.md.

Every 2023-2025 season is predicted by a model trained on the other two, so no ball is scored by
a model that saw it. Those models are saved for predict.py. Charts go to images/.

Usage: python src/analyze.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "16")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from dataset import FEATURES, ROOT, TARGET
from train import DATA, FROZEN, MIN_BIP, MODELS, hgb, season_table

SEASONS = [2023, 2024, 2025]
TYPE_INPUTS = ["ev", "gb", "ld", "fb", "pull_gb", "speed"]
N_TYPES = 5
# Written after looking at the averages of each cluster, in order of ground-ball share.
TYPE_NAMES = ["Fly-ball hitters", "Line-drive hitters", "Slow runners", "Fast, soft contact",
              "Pulled ground balls"]

IMAGES = ROOT / "images"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = LinearSegmentedColormap.from_list("blue", [
    "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlesize": 11, "axes.titlelocation": "left", "savefig.dpi": 160})


def season_models(df):
    path = MODELS / "season_models.joblib"
    if path.exists():
        return joblib.load(path)
    out = {}
    for s in SEASONS:
        d = df[df.season.isin(SEASONS) & (df.season != s)]
        out[s] = {"gbm": hgb(FROZEN["params"], FROZEN["trees"]).fit(d[FEATURES], d[TARGET]),
                  "league": float(d[TARGET].mean()), "train_seasons": sorted(set(SEASONS) - {s})}
    joblib.dump(out, path)
    return out


def rate(ax, axis="y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.3f}".lstrip("0") if v else "0")
    getattr(ax, f"{axis}axis").set_major_formatter(fmt)


def plot_effects(model, df):
    """Average hit probability when one feature is set to each value and the rest stay as is."""
    X = df[FEATURES].sample(8000, random_state=0)
    panels = [("launch_speed", np.arange(50, 113, 1.5), "Exit velocity (mph)"),
              ("launch_angle", np.arange(-40, 61, 2), "Launch angle (degrees)"),
              ("spray_angle", np.arange(-45, 46, 1.5), "Spray angle (negative = opposite field)"),
              ("sprint_speed", np.arange(24, 30.3, .25), "Sprint speed (ft/s)")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharey=True, layout="constrained")
    for ax, (col, grid, label) in zip(axes.flat, panels):
        groups = [(X, BLUE, None)]
        if col == "spray_angle":
            groups = [(X[X.is_lhb == 1], BLUE, "Left-handed"),
                      (X[X.is_lhb == 0], ORANGE, "Right-handed")]
        for part, color, name in groups:
            y = [model.predict_proba(part.assign(**{col: v}))[:, 1].mean() for v in grid]
            ax.plot(grid, y, color=color, lw=2, label=name)
        if len(groups) > 1:
            ax.legend(frameon=False, loc="upper center", ncols=2, fontsize=9)
        ax.set_xlabel(label)
        ax.set_ylim(0, .9)
        rate(ax)
    fig.supylabel("Hit probability", fontsize=10, color=MUTED)
    fig.suptitle("How each feature moves the chance of a hit", x=.01, ha="left", fontsize=13)
    fig.savefig(IMAGES / "feature_effects.png")
    plt.close(fig)


def plot_heatmaps(df):
    la = np.arange(-40, 62, 4)
    specs = [("launch_speed", np.arange(50, 114, 3), "Exit velocity (mph)"),
             ("spray_angle", np.arange(-45, 46, 5), "Spray angle (negative = opposite field)")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, layout="constrained")
    for ax, (col, edges, label) in zip(axes, specs):
        d = df[[col, "launch_angle", "p"]].dropna()
        n, _, _ = np.histogram2d(d.launch_angle, d[col], [la, edges])
        total, _, _ = np.histogram2d(d.launch_angle, d[col], [la, edges], weights=d.p)
        mean = np.where(n >= 30, total / np.maximum(n, 1), np.nan)
        mesh = ax.pcolormesh(edges, la, mean, cmap=RAMP, vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xlabel(label)
    axes[0].set_ylabel("Launch angle (degrees)")
    bar = fig.colorbar(mesh, ax=axes, shrink=.9, aspect=30)
    bar.outline.set_visible(False)
    bar.set_label("Mean hit probability")
    rate(bar.ax)
    fig.suptitle("Where hits come from, 2023–2025 (blank = under 30 balls)", x=.01, ha="left",
                 fontsize=13)
    fig.savefig(IMAGES / "heatmaps.png")
    plt.close(fig)


def plot_groups(thirds, types):
    traits = [("ld", "Line-drive rate"), ("gb", "Ground-ball rate"), ("fb", "Fly-ball rate"),
              ("pull_gb", "Pulled ground-ball rate"), ("speed", "Sprint speed")]
    left = [(TYPE_NAMES[k], g.babip, g.xbabip) for k, g in types.sort_values("babip").iterrows()]
    right = [(f"{name}: {t}", *thirds[(thirds.trait == c) & (thirds.third == t)]
              [["babip", "xbabip"]].iloc[0]) for c, name in traits[::-1] for t in ("low", "high")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, layout="constrained")
    for ax, rows, title in ((axes[0], left, "By hitter type"),
                            (axes[1], right, "By top and bottom third of one trait")):
        y = np.arange(len(rows))
        for i, color, name in ((1, BLUE, "Actual BABIP"), (2, ORANGE, "xBABIP")):
            ax.scatter([r[i] for r in rows], y + (.13 if i == 1 else -.13), s=70, color=color, edgecolor="white", lw=1.5,
                       label=name, zorder=3)
        ax.set_yticks(y, [r[0] for r in rows], color=INK)
        ax.set_ylim(-.6, len(rows) - .4)
        ax.grid(axis="y", visible=False)
        for edge in y[1:] - .5:
            ax.axhline(edge, color=GRID, lw=.8)
        ax.set_title(title)
        rate(ax, "x")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncols=2,
               loc="outside upper right")
    fig.suptitle("BABIP by batted-ball profile, 2023–2025", x=.01, ha="left", fontsize=13)
    fig.savefig(IMAGES / "profiles.png")
    plt.close(fig)


def main():
    df = pd.read_parquet(DATA)
    df["bb_type"] = df.bb_type.astype(object)
    models = season_models(df)
    final = joblib.load(MODELS / "final_model.joblib")
    df["p"] = np.nan
    for s in sorted(df.season.unique()):
        m = df.season == s
        df.loc[m, "p"] = models.get(s, final)["gbm"].predict_proba(df.loc[m, FEATURES])[:, 1]
    df.to_parquet(MODELS / "all_predictions.parquet", index=False)

    t = season_table(df)
    extra = df.groupby(["season", "batter"]).agg(
        name=("name", "first"), xbabip=("p", "mean"), rookie=("is_rookie", "first"))
    t = t.join(extra)
    t = t[(t.bip >= MIN_BIP) & t.speed.notna()].copy()
    past = t[t.index.get_level_values("season") <= 2025]

    # Thirds of each trait: cut points come from 2023-2025 only.
    rows = []
    for col in ("ld", "gb", "fb", "pull_gb", "speed", "ev"):
        third = pd.qcut(past[col], 3, labels=["low", "middle", "high"])
        for name, g in past.groupby(third, observed=True):
            rows.append({"trait": col, "third": name, "from": g[col].min(), "to": g[col].max(),
                         "batter_seasons": len(g), "babip": np.average(g.babip, weights=g.bip),
                         "xbabip": np.average(g.xbabip, weights=g.bip)})
    thirds = pd.DataFrame(rows)
    thirds.to_csv(MODELS / "traits.csv", index=False)

    scale = StandardScaler().fit(past[TYPE_INPUTS])
    km = KMeans(N_TYPES, n_init=50, random_state=0).fit(scale.transform(past[TYPE_INPUTS]))
    order = np.argsort(km.cluster_centers_[:, TYPE_INPUTS.index("gb")])  # fly balls to grounders
    rank = np.empty(N_TYPES, int)
    rank[order] = range(N_TYPES)
    dist = km.transform(scale.transform(t[TYPE_INPUTS]))
    t["type"], t["distance"] = rank[dist.argmin(1)], dist.min(1)
    t["type_name"] = [TYPE_NAMES[k] for k in t.type]
    t.reset_index().to_csv(MODELS / "types.csv", index=False)
    past = t.loc[:2025]
    types = past.groupby("type").apply(lambda g: pd.Series(
        {"babip": np.average(g.babip, weights=g.bip),
         "xbabip": np.average(g.xbabip, weights=g.bip)}))
    plot_effects(final["gbm"], df[df.season <= 2025])
    plot_heatmaps(df[df.season <= 2025])
    plot_groups(thirds, types)
    print(thirds.round(3).to_string())
    for label, g in (("2023-2025", t.loc[:2025]), ("2026", t.loc[2026:])):
        print(label)
        print(g.groupby("type").apply(lambda g: pd.Series(
            {"n": len(g), **g[TYPE_INPUTS].mean(), "babip": np.average(g.babip, weights=g.bip),
             "xbabip": np.average(g.xbabip, weights=g.bip), "rookies": g.rookie.sum()})
        ).round(3).to_string())
    typical = t.loc[:2025].query("bip >= 300").sort_values("distance").reset_index()
    for k, g in typical.groupby("type"):
        g = g.drop_duplicates("batter").head(5)
        print(TYPE_NAMES[k], "|", ", ".join(f"{n} {y}" for n, y in zip(g["name"], g.season)))


if __name__ == "__main__":
    main()
