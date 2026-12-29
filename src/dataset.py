"""Build data/processed/bip.parquet: one row per ball in play (home runs excluded).

Usage: python src/dataset.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "bip.parquet"

FEATURES = ["launch_speed", "launch_angle", "spray_angle", "sprint_speed", "is_lhb", "is_bunt"]
TARGET = "is_hit"

FIRST_SEASON = 2023
ROOKIE_MAX_BIP = 100

HITS = {"single", "double", "triple"}
OUTS = {"field_out", "force_out", "grounded_into_double_play", "double_play", "triple_play",
        "field_error", "fielders_choice", "fielders_choice_out", "sac_fly",
        "sac_fly_double_play"}
EXCLUDED = {"home_run", "sac_bunt", "sac_bunt_double_play", "catcher_interf"}

KEY = ["game_pk", "at_bat_number"]
COLUMNS = KEY + ["game_date", "game_year", "batter", "stand", "events", "des", "bb_type",
                 "home_team", "launch_speed", "launch_angle", "hc_x", "hc_y", "babip_value",
                 "estimated_ba_using_speedangle"]


def load_raw():
    files = sorted((RAW / "statcast").glob("*/*.parquet"))
    frames = (pd.read_parquet(f, columns=COLUMNS) for f in files)
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    df["game_date"] = pd.to_datetime(df["game_date"])
    return df


def build():
    df = load_raw()
    if df.duplicated(KEY).any():
        raise ValueError(f"{df.duplicated(KEY).sum()} duplicate balls in raw data")
    unknown = set(df.events.dropna()) - HITS - OUTS - EXCLUDED
    if unknown or df.events.isna().any():
        raise ValueError(f"Unclassified events: {unknown}, missing: {df.events.isna().sum()}")

    df = df[~df.events.isin(EXCLUDED)].copy()
    df[TARGET] = df.events.isin(HITS).astype("int8")
    df["is_lhb"] = (df.stand == "L").astype("int8")
    df["is_bunt"] = df.des.str.contains(r"\bbunt", case=False, na=False).astype("int8")
    # Angle from home plate: 0 = centre field, positive = pull side for either hand.
    angle = np.degrees(np.arctan2(df.hc_x - 125.42, 198.27 - df.hc_y))
    df["spray_angle"] = np.where(df.stand == "L", angle, -angle)

    speed = pd.concat(
        pd.read_parquet(f, columns=["player_id", "sprint_speed"]).assign(game_year=int(f.stem))
        for f in sorted((RAW / "sprint_speed").glob("*.parquet")))
    df = df.merge(speed.rename(columns={"player_id": "batter"}),
                  on=["batter", "game_year"], how="left", validate="many_to_one")

    people = pd.read_parquet(RAW / "people.parquet")
    df = df.merge(people, on="batter", how="left", validate="many_to_one")
    df["debut_date"] = pd.to_datetime(df.debut_date)
    # Rookie: debuted inside the data window with under 100 career balls in play before this
    # season. Counting only debut seasons would miss players first called up last September.
    counts = df.groupby(["batter", "game_year"]).size().unstack(fill_value=0)
    prior = (counts.cumsum(axis=1) - counts).stack().rename("prior_bip")
    df = df.join(prior, on=["batter", "game_year"])
    df["is_rookie"] = (df.debut_date.dt.year >= FIRST_SEASON) & (df.prior_bip < ROOKIE_MAX_BIP)

    df["split"] = df.game_year.map({2023: "train", 2024: "train", 2025: "val", 2026: "test"})
    df = df.rename(columns={"game_year": "season", "estimated_ba_using_speedangle": "savant_xba"})
    # `events`, `babip_value`, `savant_xba` are kept for checks and comparison, never as inputs.
    keep = KEY + ["game_date", "season", "split", "batter", "name", "debut_date",
                  "is_rookie", "home_team", "events", "bb_type", "babip_value",
                  "savant_xba"] + FEATURES + [TARGET]
    return df[keep].sort_values(["game_date"] + KEY).reset_index(drop=True)


def check(df):
    print(f"babip_value disagreements: {(df.babip_value != df[TARGET]).sum()}")
    for season, g in df.groupby("season"):
        off = pd.read_parquet(RAW / "official_hitting" / f"{season}.parquet").set_index("batter")
        off = pd.DataFrame({"bip": off.ab - off.so - off.hr + off.sf, "hits": off.h - off.hr})
        ours = g.groupby("batter")[TARGET].agg(bip="size", hits="sum")
        off, ours = off[off.bip > 0].align(ours, fill_value=0)
        bad = (off != ours).any(axis=1)
        print(f"{season}: BIP {ours.bip.sum()} vs official {off.bip.sum()}, "
              f"hits {ours.hits.sum()} vs {off.hits.sum()}, "
              f"BABIP {ours.hits.sum() / ours.bip.sum():.4f}, "
              f"batters matching exactly {(~bad).sum()}/{len(bad)}")
        if bad.any():
            print(off[bad].join(ours[bad], lsuffix="_official", rsuffix="_ours").head(8))


if __name__ == "__main__":
    data = build()
    check(data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT, index=False)
    print(f"wrote {len(data)} rows to {OUT}")
