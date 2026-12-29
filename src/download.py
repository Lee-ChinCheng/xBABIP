"""Download Baseball Savant and MLB Stats API data into data/raw (cached).

Usage: python src/download.py [--seasons 2023 2024 2025 2026]
"""
import argparse
import io
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SAVANT = "https://baseballsavant.mlb.com"
STATS_API = "https://statsapi.mlb.com/api/v1"
ROW_LIMIT = 25_000  # Savant truncates larger results silently


def get(url, params=None, retries=4):
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(5 * 2**attempt)


def read_savant_csv(url, params):
    text = get(url, params).content.decode("utf-8-sig")
    return pd.read_csv(io.StringIO(text), low_memory=False)


def weeks(season):
    """Seven-day windows covering every regular-season date, overseas openers included."""
    start, end = date(season, 3, 15), date(season, 10, 5)
    while start <= end:
        yield start, min(start + timedelta(days=6), end)
        start += timedelta(days=7)


def download_batted_balls(season):
    out = RAW / "statcast" / str(season)
    out.mkdir(parents=True, exist_ok=True)
    for start, end in weeks(season):
        path = out / f"{start}.parquet"
        if path.exists():
            continue
        df = read_savant_csv(f"{SAVANT}/statcast_search/csv", {
            "all": "true", "type": "details", "player_type": "batter",
            "hfGT": "R|", "hfPR": r"hit\.\.into\.\.play|",
            "game_date_gt": start, "game_date_lt": end,
        })
        if "game_pk" not in df.columns:
            raise RuntimeError(f"Unexpected Savant response for {start}: {list(df.columns)[:3]}")
        if len(df) >= ROW_LIMIT:
            raise RuntimeError(f"{start}: {len(df)} rows, probably truncated; use a shorter window")
        if df.empty:  # before opening day or after the finale; never cache it
            continue
        # Mixed-type columns differ between weeks, so store what they share: text or number.
        for col in df.columns[df.dtypes == object]:
            df[col] = df[col].astype("string")
        df.to_parquet(path, index=False)
        print(f"{start}..{end}: {len(df)}", flush=True)
        time.sleep(1)
    total = sum(len(pd.read_parquet(f, columns=["game_pk"])) for f in out.glob("*.parquet"))
    print(f"batted balls {season}: {total}", flush=True)
    if total < 100_000:  # a wrong filter returns an empty table, not an error
        raise RuntimeError(f"{season}: only {total} batted balls, expected about 120,000")


def download_sprint_speed(season):
    path = RAW / "sprint_speed" / f"{season}.parquet"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = read_savant_csv(f"{SAVANT}/leaderboard/sprint_speed", {
        "min_season": season, "max_season": season, "position": "", "team": "",
        "min": 0, "csv": "true",
    })
    df.to_parquet(path, index=False)
    print(f"sprint speed {season}: {len(df)}")


def download_official_hitting(season):
    """Official season totals, used only to check our BABIP."""
    path = RAW / "official_hitting" / f"{season}.parquet"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, offset = [], 0
    while True:
        block = get(f"{STATS_API}/stats", {
            "stats": "season", "group": "hitting", "season": season, "sportIds": 1,
            "gameType": "R", "playerPool": "ALL", "limit": 500, "offset": offset,
        }).json()["stats"][0]
        for s in block["splits"]:
            st = s["stat"]
            rows.append({"batter": s["player"]["id"], "name": s["player"]["fullName"],
                         "ab": st["atBats"], "h": st["hits"], "hr": st["homeRuns"],
                         "so": st["strikeOuts"], "sf": st["sacFlies"]})
        offset += len(block["splits"])
        if not block["splits"] or offset >= block["totalSplits"]:
            break
    pd.DataFrame(rows).to_parquet(path, index=False)
    print(f"official hitting {season}: {len(rows)}")


def download_people():
    """Name and MLB debut date for every batter in all seasons downloaded so far."""
    path = RAW / "people.parquet"
    ids = sorted(set().union(*(
        pd.read_parquet(f).batter for f in (RAW / "official_hitting").glob("*.parquet"))))
    if path.exists() and set(ids) <= set(pd.read_parquet(path).batter):
        return
    rows = []
    for i in range(0, len(ids), 100):
        people = get(f"{STATS_API}/people", {
            "personIds": ",".join(map(str, ids[i:i + 100])),
            "fields": "people,id,fullName,mlbDebutDate"}).json()["people"]
        rows += [{"batter": p["id"], "name": p["fullName"],
                  "debut_date": p.get("mlbDebutDate")} for p in people]
    pd.DataFrame(rows).to_parquet(path, index=False)
    print(f"people: {len(rows)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seasons", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    seasons = ap.parse_args().seasons
    for season in seasons:
        download_batted_balls(season)
        download_sprint_speed(season)
        download_official_hitting(season)
    download_people()
