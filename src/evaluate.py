"""Section 6 of plan.md on the 2026 test season, using the frozen model.

Usage: python src/evaluate.py            # one-time evaluation; refuses to run twice
       python src/evaluate.py --dry-run  # same code on 2025 with the 2023-2024 model
"""
import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "16")

import joblib
import numpy as np
import pandas as pd

from dataset import FEATURES, TARGET
from train import (DATA, FROZEN, MIN_BIP, MODELS, calibration, cluster_ci, fit_models, losses,
                   predict_all, season_table)

REPS = 4000


def wrmse(w, err2):
    w, err2 = np.asarray(w), np.asarray(err2)
    return (w * err2).sum(-1) / w.sum(-1)


def rmse_gap(w, a, b, seed=0):
    """RMSE(a) - RMSE(b) and its 95% interval over resampled batters; a, b: squared errors."""
    w, a, b = map(np.asarray, (w, a, b))
    i = np.random.default_rng(seed).integers(0, len(w), (REPS, len(w)))
    boot = np.sqrt(wrmse(w[i], a[i])) - np.sqrt(wrmse(w[i], b[i]))
    return [float(np.sqrt(wrmse(w, a)) - np.sqrt(wrmse(w, b))),
            *map(float, np.percentile(boot, [2.5, 97.5]))]


def rmse_r2(w, y, x, seed=0):
    w, y, x = map(np.asarray, (w, y, x))
    i = np.random.default_rng(seed).integers(0, len(w), (REPS, len(w)))

    def scores(w, y, x):
        mse, mean = wrmse(w, (y - x) ** 2), (w * y).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)
        return np.sqrt(mse), 1 - mse / wrmse(w, (y - mean) ** 2)
    (rmse, r2), (br, b2) = scores(w, y, x), scores(w[i], y[i], x[i])
    return {"rmse": float(rmse), "rmse_ci": np.percentile(br, [2.5, 97.5]).tolist(),
            "r2": float(r2), "r2_ci": np.percentile(b2, [2.5, 97.5]).tolist()}


def same_period(d, preds, ridge):
    """6.1: per-ball scores on every ball, batter scores by BIP threshold."""
    y = d[TARGET].to_numpy()
    loss = {k: losses(y, p) for k, p in preds.items()}
    out = {"balls": len(d), "batters": int(d.batter.nunique()), "babip": float(y.mean()),
           "per_ball": {k: {"log_loss": float(loss[k].mean()),
                            "brier": float(np.mean((p - y) ** 2))} for k, p in preds.items()},
           "log_loss_gap_vs": {k: cluster_ci(d.batter, loss["gbm"] - loss[k])
                               for k in preds if k != "gbm"},
           "calibration_slope": calibration(y, preds["gbm"]),
           "bias": float(preds["gbm"].mean() - y.mean()),
           "bias_by_type": {t: float(preds["gbm"][m].mean() - y[m].mean())
                            for t in ("ground_ball", "line_drive", "fly_ball", "popup")
                            for m in [(d.bb_type == t).to_numpy(bool)]}}
    edges = np.linspace(0, 1, 11)
    b = pd.DataFrame({"bin": np.digitize(preds["gbm"], edges[1:-1]), "p": preds["gbm"], "y": y})
    out["calibration_curve"] = b.groupby("bin").agg(
        n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean")).to_dict("records")
    g = d.assign(**preds).groupby("batter").agg(
        n=(TARGET, "size"), y=(TARGET, "mean"), **{k: (k, "mean") for k in preds})
    g["ridge"] = ridge.reindex(g.index)
    out["by_batter"] = {}
    for floor in (100, 200, 300):
        t = g[g.n >= floor]
        models = [*preds, "ridge"]
        out["by_batter"][f">={floor}"] = {
            "batters": len(t), **{k: rmse_r2(t.n, t.y, t[k]) for k in models},
            "rmse_gap_vs": {k: rmse_gap(t.n, (t.y - t.gbm) ** 2, (t.y - t[k]) ** 2)
                            for k in models if k != "gbm"}}
    return out


def future(d, p, league):
    """6.2: first 60 days predicting the rest of the season."""
    early = d.game_date < d.game_date.min() + pd.Timedelta(days=60)
    d = d.assign(p=p)
    a = d[early].groupby("batter").agg(n=("p", "size"), x=("p", "mean"), y=(TARGET, "mean"),
                                       rookie=("is_rookie", "first"))
    b = d[~early].groupby("batter").agg(N=("p", "size"), Y=(TARGET, "mean"))
    j = a.join(b, how="inner")
    j = j[(j.n >= 50) & (j.N >= 100)]

    def shrink(v, k):
        return (j.n * v + k * league) / (j.n + k)
    guess = pd.DataFrame({"1_league": league, "2_babip": j.y,
                          "3_babip_shrunk": shrink(j.y, FROZEN["k_babip"]), "4_xbabip": j.x,
                          "5_xbabip_talent": shrink(j.x, FROZEN["k_xbabip"])}, index=j.index)
    out = {}
    for name, m in (("all", j.N > 0), ("rookies", j.rookie)):
        e = guess[m].sub(j.Y[m], axis=0) ** 2
        w = j.N[m]
        out[name] = {"batters": int(m.sum()),
                     "rmse": {k: float(np.sqrt(wrmse(w, e[k]))) for k in e},
                     "talent_gap_vs": {k: rmse_gap(w, e["5_xbabip_talent"], e[k])
                                       for k in ("1_league", "3_babip_shrunk")}}
    return out


def luck_table(d, p, league):
    """6.4: league-wide error of the same season removed, then z scaled by its 2025 spread."""
    bias = p.mean() - d[TARGET].mean()
    g = d.assign(p=p, v=p * (1 - p)).groupby("batter").agg(
        name=("name", "first"), rookie=("is_rookie", "first"), bip=("p", "size"),
        babip=(TARGET, "mean"), xbabip=("p", "mean"), v=("v", "sum"))
    g["luck"] = g.babip - (g.xbabip - bias)
    g["z"] = g.luck / (np.sqrt(g.v) / g.bip) / FROZEN["z_sd"]
    g["xbabip_talent"] = ((g.bip * g.xbabip + FROZEN["k_xbabip"] * league)
                          / (g.bip + FROZEN["k_xbabip"]))
    g["verdict"] = np.select([g.z > 1.5, g.z < -1.5], ["lucky", "unlucky"], "normal")
    return g[g.bip >= MIN_BIP].drop(columns="v").sort_values("z")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true")
    dry = ap.parse_args().dry_run
    tag, season = ("dryrun_2025", 2025) if dry else ("test_2026", 2026)
    path = MODELS / f"{tag}_report.json"
    if path.exists() and not dry:
        raise SystemExit(f"{path} exists: the test season is scored only once (plan.md 5.4)")

    df = pd.read_parquet(DATA, filters=[("season", "<=", season)])
    df["bb_type"] = df.bb_type.astype(object)
    d = df[df.season == season].reset_index(drop=True)
    if dry:
        gb = joblib.load(MODELS / "val_model.joblib")["gbm"]
        models = fit_models(df[df.season < season], gb)
    else:
        models = joblib.load(MODELS / "final_model.joblib")
        assert models["frozen"] == FROZEN and models["features"] == FEATURES
    preds = predict_all(models, d)
    ours = preds["gbm"]
    s = season_table(d).droplevel("season")
    ridge = pd.Series(models["ridge"].predict(s.drop(columns=["bip", "babip"])), index=s.index)
    rk = d.is_rookie.to_numpy(bool)

    report = {"season": season, "league_mean_train": models["league"],
              "all": same_period(d, preds, ridge),
              "rookies": same_period(d[rk], {k: v[rk] for k, v in preds.items()}, ridge),
              "future": future(d, ours, models["league"])}
    luck = luck_table(d, ours, models["league"])
    report["luck"] = {"z_sd": float(luck.z.std()), "verdicts": luck.verdict.value_counts().to_dict(),
                      "rookie_verdicts": luck[luck.rookie].verdict.value_counts().to_dict()}
    a, r = report["all"], report["rookies"]
    rivals = ("league", "xba_rescaled")
    report["success"] = {
        "6.1_all": all(a["log_loss_gap_vs"][k][0] < 0 and
                       a["by_batter"][">=100"]["rmse_gap_vs"][k][0] < 0 for k in rivals),
        "6.1_rookies_same_direction": all(
            r["log_loss_gap_vs"][k][0] < 0 and
            r["by_batter"][">=100"]["rmse_gap_vs"][k][0] < 0 for k in rivals),
        "6.2": all(v[2] < 0 for v in report["future"]["all"]["talent_gap_vs"].values())}
    path.write_text(json.dumps(report, indent=2))
    luck.to_csv(MODELS / f"{tag}_players.csv")
    d[["batter", "name", "game_date", "is_rookie", "bb_type", TARGET]].assign(**preds).to_parquet(
        MODELS / f"{tag}_predictions.parquet", index=False)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
