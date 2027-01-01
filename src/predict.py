"""xBABIP, talent estimate and luck score for a batter over any dates since 2023.

Each season is scored by a model that was not trained on it. Run train.py --final and analyze.py
first.

Usage: python src/predict.py "Matt Shaw" --start 2025-01-01 --end 2025-12-31
       python src/predict.py 807713                # by MLB player id, latest season
"""
import argparse
import os
import unicodedata

os.environ.setdefault("OMP_NUM_THREADS", "16")

import joblib
import numpy as np
import pandas as pd

from dataset import FEATURES, TARGET
from train import DATA, FROZEN, MODELS


def plain(text):
    """Lower case without accents, so "Jose Ramirez" finds "José Ramírez"."""
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in text if not unicodedata.combining(c)).casefold().strip()


def find_batter(df, query):
    if query.isdigit():
        hits = df[df.batter == int(query)]
    else:
        names = df.drop_duplicates("batter").set_index("batter").name.map(plain)
        exact = names[names == plain(query)]
        found = exact if len(exact) else names[names.str.contains(plain(query), regex=False)]
        hits = df[df.batter.isin(found.index)]
    people = hits.groupby("batter").agg(name=("name", "first"), last=("season", "max"))
    if people.empty:
        raise SystemExit(f"No batter matches {query!r}")
    if len(people) > 1:
        raise SystemExit(f"Several batters match {query!r}; use the id:\n{people.to_string()}")
    return people.index[0]


def score(df, batter, start, end):
    """Summary over the dates, which may span seasons."""
    past = joblib.load(MODELS / "season_models.joblib")
    final = joblib.load(MODELS / "final_model.joblib")
    mine = df[(df.batter == batter) & df.game_date.between(start, end)]
    if mine.empty:
        raise SystemExit("No balls in play in these dates")
    parts = []
    for season in sorted(mine.season.unique()):
        m = past.get(season, final)
        d = df[df.season == season]
        d = d.assign(p=m["gbm"].predict_proba(d[FEATURES])[:, 1], league=m["league"])
        d["bias"] = d.p.mean() - d[TARGET].mean()  # league-wide error in this season
        parts.append(d[d.index.isin(mine.index)])
    d = pd.concat(parts)
    n, k = len(d), FROZEN["k_xbabip"]
    luck = (d[TARGET] - d.p + d.bias).mean()
    z = luck / (np.sqrt((d.p * (1 - d.p)).sum()) / n) / FROZEN["z_sd"]
    return {"name": d["name"].iloc[0],
            "first": d.game_date.min().date(), "last": d.game_date.max().date(), "bip": n,
            "babip": d[TARGET].mean(), "xbabip": d.p.mean(),
            "talent": (d.p.sum() + k * d.league.mean()) / (n + k), "luck": luck, "z": z,
            "verdict": "lucky, may fall" if z > 1.5 else
                       "unlucky, may rise" if z < -1.5 else "within normal variation"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("batter", help="name, part of a name, or MLB player id")
    ap.add_argument("--start", type=pd.Timestamp)
    ap.add_argument("--end", type=pd.Timestamp)
    args = ap.parse_args()
    df = pd.read_parquet(DATA)
    batter = find_batter(df, args.batter)
    last = int(df[df.batter == batter].season.max())
    end = args.end or df.game_date.max()
    start = args.start or pd.Timestamp(min(last, end.year), 1, 1)
    r = score(df, batter, start, end)
    print(f"{r['name']}, {r['first']} to {r['last']}, {r['bip']} balls in play")
    print(f"  BABIP          {r['babip']:.3f}")
    print(f"  xBABIP         {r['xbabip']:.3f}   what these batted balls usually produce")
    print(f"  xBABIP_talent  {r['talent']:.3f}   best guess for later")
    print(f"  luck           {r['luck']:+.3f}   z = {r['z']:+.2f}: {r['verdict']}")
    if r["bip"] < 50:
        print("  Under 50 balls in play: treat every number here as very uncertain.")


if __name__ == "__main__":
    main()
