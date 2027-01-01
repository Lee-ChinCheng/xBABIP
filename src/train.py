"""Train the models in plan.md. Never reads the 2026 test season. Runs on the CPU only.

Usage: python src/train.py [--threads 16]           # steps 3-5: 2023-2024, all choices on 2025
       python src/train.py --final [--threads 16]   # refit the frozen settings on 2023-2025
"""
import argparse
import json
import os
from pathlib import Path

_ap = argparse.ArgumentParser(description=__doc__)
_ap.add_argument("--threads", type=int, default=16)
_ap.add_argument("--final", action="store_true")
if __name__ == "__main__":  # OpenMP reads this once, when scikit-learn is first imported
    os.environ["OMP_NUM_THREADS"] = str(_ap.parse_args().threads)

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from dataset import FEATURES, OUT as DATA, ROOT, TARGET

MODELS = ROOT / "models"

# Rules from plan.md section 5, fixed before training.
MAX_TREES, PATIENCE = 2000, 50
ROUND_SIZE, TOLERANCE = 30, 0.0005
MIN_BIP = 100
# Search range for each parameter; all are sampled on a log scale.
SPACE = {"learning_rate": (0.02, 0.2), "max_leaf_nodes": (8, 128),
         "min_samples_leaf": (20, 1000), "l2_regularization": (0.001, 100)}
INTEGER = {"max_leaf_nodes", "min_samples_leaf"}
EDGE = 0.05  # within 5% of either end of the log range counts as "on the boundary"
MONOTONIC = [int(f == "sprint_speed") for f in FEATURES]
# Chosen on 2025 by the search below and frozen before 2026 was opened.
FROZEN = {"params": {"learning_rate": 0.08249262188968495, "max_leaf_nodes": 23,
                     "min_samples_leaf": 989, "l2_regularization": 80.20042946292304},
          "trees": 1494, "k_xbabip": 418, "k_babip": 614, "z_sd": 1.14}
CONTINUOUS = ["launch_speed", "launch_angle", "spray_angle", "sprint_speed"]


def losses(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.where(y == 1, np.log(p), np.log1p(-p))


def hgb(params, trees, seed=0):
    return HistGradientBoostingClassifier(
        loss="log_loss", max_iter=trees, early_stopping=False, monotonic_cst=MONOTONIC,
        random_state=seed, **params)


def best_trees(params, train, val):
    """Trees at the lowest 2025 log loss, stopping after PATIENCE rounds without a new low."""
    X, y = train[FEATURES], train[TARGET]
    for trees in (250, 500, 1000, MAX_TREES):
        model = hgb(params, trees).fit(X, y)
        curve = np.array([losses(val[TARGET], p[:, 1]).mean()
                          for p in model.staged_predict_proba(val[FEATURES])])
        best = 0
        for i, loss in enumerate(curve):
            if loss < curve[best]:
                best = i
            elif i - best >= PATIENCE:
                return best + 1, curve[best], False
    return best + 1, curve[best], True


def sample(rng, space):
    out = {}
    for name, (lo, hi) in space.items():
        v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        out[name] = int(round(v)) if name in INTEGER else v
    return out


def edges(params, space):
    found = {}
    for name, (lo, hi) in space.items():
        pos = np.log(params[name] / lo) / np.log(hi / lo)
        if pos < EDGE or pos > 1 - EDGE:
            found[name] = "low" if pos < EDGE else "high"
    return found


def search(train, val):
    rng, space, runs, notes = np.random.default_rng(0), dict(SPACE), [], []
    for round_no in (1, 2):
        for i in range(ROUND_SIZE):
            params = sample(rng, space)
            trees, loss, capped = best_trees(params, train, val)
            runs.append({**params, "trees": trees, "log_loss": loss, "hit_cap": capped,
                         "round": round_no})
            print(f"[{len(runs):2d}] {loss:.5f} trees={trees} {params}", flush=True)
        ordered = [r["log_loss"] for r in runs]
        best = min(runs, key=lambda r: r["log_loss"])
        late_gain = min(ordered[:-10]) - min(ordered)
        on_edge = edges(best, space)
        notes.append({"round": round_no, "best": min(ordered), "late_gain": late_gain,
                      "on_edge": on_edge})
        print("round summary", notes[-1], flush=True)
        if not on_edge and late_gain <= TOLERANCE:
            break
        for name, side in on_edge.items():  # extend the range past the edge that was hit
            lo, hi = space[name]
            space[name] = (max(lo / 4, 2), hi) if side == "low" and name in INTEGER else \
                (lo / 4, hi) if side == "low" else (lo, hi * 4)
    usable = [r for r in runs if not r["hit_cap"]]
    floor = min(r["log_loss"] for r in usable)
    # Settings within TOLERANCE are ties: take the fewest leaves, then the lowest loss.
    chosen = min((r for r in usable if r["log_loss"] <= floor + TOLERANCE),
                 key=lambda r: (r["max_leaf_nodes"], r["log_loss"]))
    return chosen, runs, notes


def logistic():
    """Additive spline model. It cannot take NaN, so median-fill and flag the missing values."""
    numeric = make_pipeline(SimpleImputer(strategy="median"),
                            SplineTransformer(n_knots=8, knots="quantile"), StandardScaler())
    return make_pipeline(
        ColumnTransformer([("spline", numeric, CONTINUOUS),
                           ("flags", "passthrough", ["is_lhb", "is_bunt"]),
                           ("missing", MissingIndicator(features="all"), CONTINUOUS)]),
        LogisticRegression(max_iter=2000))


def season_table(df):
    """One row per batter-season: aggregated batted-ball profile and BABIP."""
    d = df.assign(gb=df.bb_type == "ground_ball", ld=df.bb_type == "line_drive",
                  fb=df.bb_type == "fly_ball", pu=df.bb_type == "popup",
                  hard=df.launch_speed >= 95,
                  pull_gb=(df.bb_type == "ground_ball") & (df.spray_angle > 15))
    return d.groupby(["season", "batter"]).agg(
        bip=(TARGET, "size"), babip=(TARGET, "mean"), ev=("launch_speed", "mean"),
        la=("launch_angle", "mean"), la_sd=("launch_angle", "std"), gb=("gb", "mean"),
        ld=("ld", "mean"), fb=("fb", "mean"), pu=("pu", "mean"), hard=("hard", "mean"),
        pull_gb=("pull_gb", "mean"), speed=("sprint_speed", "mean"),
        lhb=("is_lhb", "mean"), bunt=("is_bunt", "mean"))


def fit_models(train, gb):
    """Baselines fitted on `train`, next to an already fitted main model."""
    # Savant xBA counts home runs as hits, so rescale it on train. A few balls have no xBA.
    known = train.savant_xba.notna()
    xba = LinearRegression().fit(train.loc[known, ["savant_xba"]], train.loc[known, TARGET])
    # Player-season comparison model: no per-ball output, so only player-level scores.
    seasons = season_table(train)
    seasons = seasons[seasons.bip >= MIN_BIP]
    ridge = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(seasons.drop(columns=["bip", "babip"]), seasons.babip,
              ridge__sample_weight=seasons.bip)
    return {"gbm": gb, "logistic": logistic().fit(train[FEATURES], train[TARGET]), "xba": xba,
            "xba_missing": float(train.loc[~known, TARGET].mean()), "ridge": ridge,
            "league": float(train[TARGET].mean())}


def predict_all(m, df):
    """Hit probability for every ball from each per-ball model."""
    xba = np.where(df.savant_xba.isna(), m["xba_missing"],
                   m["xba"].predict(df[["savant_xba"]].fillna(0)))
    return {"league": np.full(len(df), m["league"]),
            "logistic": m["logistic"].predict_proba(df[FEATURES])[:, 1],
            "gbm": m["gbm"].predict_proba(df[FEATURES])[:, 1],
            "xba_rescaled": np.clip(xba, 0.001, 0.999)}


def cluster_ci(batter, diff, reps=2000, seed=0):
    """Mean difference and 95% interval, resampling whole batters."""
    g = pd.DataFrame({"b": np.asarray(batter), "d": np.asarray(diff)}).groupby("b").d
    s, n = g.sum().to_numpy(), g.size().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (reps, len(s)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    return [float(np.mean(diff)), *map(float, np.percentile(boot, [2.5, 97.5]))]


def player_metrics(val, p):
    g = val.assign(p=p).groupby("batter").agg(n=("p", "size"), x=("p", "mean"),
                                              y=(TARGET, "mean"))
    g = g[g.n >= MIN_BIP]
    w = g.n / g.n.sum()
    mse = (w * (g.y - g.x) ** 2).sum()
    var = (w * (g.y - (w * g.y).sum()) ** 2).sum()
    return {"rmse": float(mse ** .5), "r2": float(1 - mse / var), "players": len(g)}


def calibration(y, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    fit = LogisticRegression(C=1e9).fit(np.asarray(z).reshape(-1, 1), y)
    return float(fit.coef_[0, 0])


def estimate_k(val, p, mean, reps=200):
    """k that best predicts one random half of a batter's 2025 from the other half.

    Returns k for xBABIP (p) and, as a reference, for raw BABIP, with batter-bootstrap ranges.
    """
    ks = np.geomspace(1, 5000, 200)
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"b": val.batter.to_numpy(), "p": p, "y": val[TARGET].to_numpy()})
    codes, uniq = pd.factorize(d.b)
    m = len(uniq)
    out = {}
    for name in ("p", "y"):
        err = np.zeros((m, len(ks)))
        rng_s = np.random.default_rng(1)
        for _ in range(reps):
            a = rng_s.random(len(d)) < 0.5
            na, nb = np.bincount(codes[a], minlength=m), np.bincount(codes[~a], minlength=m)
            sa = np.bincount(codes[a], d[name].to_numpy()[a], minlength=m)
            sb = np.bincount(codes[~a], d.y.to_numpy()[~a], minlength=m)
            ok = (na >= 25) & (nb >= 25)
            pred = (sa[ok, None] + ks * mean) / (na[ok, None] + ks)
            err[ok] += nb[ok, None] * (sb[ok, None] / nb[ok, None] - pred) ** 2
        boot = [ks[err[rng.integers(0, m, m)].sum(0).argmin()] for _ in range(1000)]
        out["xbabip" if name == "p" else "babip"] = {
            "k": float(ks[err.sum(0).argmin()]),
            "ci": [float(v) for v in np.percentile(boot, [2.5, 97.5])]}
    return out


def final():
    df = pd.read_parquet(DATA, filters=[("season", "<", 2026)])
    df["bb_type"] = df.bb_type.astype(object)
    gb = hgb(FROZEN["params"], FROZEN["trees"]).fit(df[FEATURES], df[TARGET])
    joblib.dump({**fit_models(df, gb), "frozen": FROZEN, "features": FEATURES,
                 "train_seasons": [2023, 2024, 2025]}, MODELS / "final_model.joblib")
    print(f"trained on {len(df)} balls, seasons {sorted(df.season.unique())}")


def main():
    MODELS.mkdir(exist_ok=True)
    df = pd.read_parquet(DATA, filters=[("season", "<", 2026)])
    df["bb_type"] = df.bb_type.astype(object)  # plain bool masks, not nullable ones
    train = df[df.season <= 2024].reset_index(drop=True)
    val = df[df.season == 2025].reset_index(drop=True)
    y, league = val[TARGET].to_numpy(), float(train[TARGET].mean())
    report = {"rows": {"train": len(train), "val": len(val)}, "league_mean_train": league}

    chosen, runs, notes = search(train, val)
    params = {k: chosen[k] for k in SPACE}
    gb = hgb(params, chosen["trees"]).fit(train[FEATURES], train[TARGET])

    models = fit_models(train, gb)
    preds = predict_all(models, val)

    report["search"] = {"rounds": notes, "chosen": chosen}
    report["val"] = {k: {"log_loss": float(losses(y, p).mean()),
                         "brier": float(np.mean((p - y) ** 2)), **player_metrics(val, p)}
                     for k, p in preds.items()}

    va = season_table(val)
    va = va[va.bip >= MIN_BIP]
    w, e = va.bip / va.bip.sum(), va.babip - models["ridge"].predict(va.drop(columns=["bip", "babip"]))
    mse, mean = (w * e ** 2).sum(), (w * va.babip).sum()
    report["val"]["ridge_season"] = {"rmse": float(mse ** .5), "players": len(va),
                                     "r2": float(1 - mse / (w * (va.babip - mean) ** 2).sum())}

    p = preds["gbm"]
    loss = {k: losses(y, q) for k, q in preds.items()}
    gaps = {k: cluster_ci(val.batter, loss["gbm"] - loss[k])
            for k in ("league", "logistic", "xba_rescaled")}
    by_type = {t: float(p[val.bb_type == t].mean() - y[val.bb_type == t].mean())
               for t in ("ground_ball", "line_drive", "fly_ball", "popup")}

    def xbabip(model):
        g = pd.Series(model.predict_proba(val[FEATURES])[:, 1]).groupby(val.batter)
        return g.mean()[g.size() >= MIN_BIP]

    seeds = pd.concat([xbabip(hgb(params, chosen["trees"], s).fit(
        train[FEATURES], train[TARGET])) for s in range(1, 6)], axis=1)
    # Stricter check: also redraw the training batters, since the seed changes very little.
    groups, redraw = train.groupby("batter").indices, []
    ids = np.array(list(groups))
    for s in range(1, 6):
        pick = np.random.default_rng(s).choice(ids, len(ids))
        part = train.iloc[np.concatenate([groups[i] for i in pick])]
        redraw.append(xbabip(hgb(params, chosen["trees"], s).fit(part[FEATURES], part[TARGET])))

    def spread(t):  # mean absolute difference between pairs of refits
        v = t.to_numpy()
        return float(np.mean([np.abs(v[:, i] - v[:, j]).mean()
                              for i in range(5) for j in range(i)]))

    slope, bias = calibration(y, p), float(p.mean() - y.mean())
    redraw = spread(pd.concat(redraw, axis=1))
    report["gates"] = {
        "1_beats_league": {"gap_ci": gaps["league"], "pass": gaps["league"][2] < 0},
        "2_beats_logistic": {"gap_ci": gaps["logistic"], "pass": gaps["logistic"][2] < 0},
        "3_calibrated": {"slope": slope, "bias": bias,
                         "pass": .95 <= slope <= 1.05 and abs(bias) <= .005},
        "4_by_type": {"bias": by_type, "pass": all(
            abs(by_type[t]) <= .015 for t in ("ground_ball", "line_drive", "fly_ball"))},
        "5_reproducible": {"seed_spread": spread(seeds), "redraw_spread": redraw,
                           "pass": spread(seeds) <= .003}}
    report["gap_vs_xba_ci"] = gaps["xba_rescaled"]
    report["k"] = estimate_k(val, p, league)
    # Noise a perfect model would leave, per ball: p(1-p), against the plan's 0.3 * 0.7.
    report["noise"] = {"mean_p(1-p)": float((p * (1 - p)).mean()),
                       "league_p(1-p)": league * (1 - league)}

    pd.DataFrame(runs).to_csv(MODELS / "search.csv", index=False)
    (MODELS / "val_report.json").write_text(json.dumps(report, indent=2, default=float))
    joblib.dump({"gbm": gb, "params": params, "trees": chosen["trees"], "features": FEATURES,
                 "train_seasons": [2023, 2024]}, MODELS / "val_model.joblib")
    val[["batter", "name", "game_date", "is_rookie", "bb_type", TARGET]].assign(
        **preds).to_parquet(MODELS / "val_predictions.parquet", index=False)
    print(json.dumps({k: v for k, v in report.items()}, indent=2, default=float))


if __name__ == "__main__":
    final() if _ap.parse_args().final else main()
