# xBABIP
xBABIP prediction for MLB rookie players<br>

<p align="center">
  <img src="./images/xbabip_main.PNG" alt="main" width="1000" height="696"/>
</p>

---

This is a regression model for expected BABIP (xBABIP) prediction, especially for first-year players.
( highly recommended for Fantasy Baseball players )

- Batting Average on Balls In Play (BABIP)<br>
This statistic is commonly used to evaluate a baseball hitter's "luck"
For a detailed definition and explanation, visit FanGraphs: https://library.fangraphs.com/pitching/babip/

---
## Data

The data is not included in this repository. Run these scripts from the repository root to download it and build the dataset (Python 3.11):

```bash
pip install pandas numpy requests pyarrow

python src/download.py   # download raw data into data/raw/
python src/dataset.py    # build data/processed/bip.parquet
```

| Script | What it does |
|---|---|
| `src/download.py` | Downloads the 2023–2026 regular seasons: batted balls and sprint speed from [Baseball Savant](https://baseballsavant.mlb.com), and official hitting totals and debut dates from the MLB Stats API. Weeks already downloaded are skipped, so it can be re-run after an interruption. Use `--seasons 2025 2026` to download only some seasons; the rookie flag needs all of them. |
| `src/dataset.py` | Keeps balls in play (no home runs or sacrifice bunts), builds the model features and the hit label, and compares every batter's BABIP inputs with the official totals. |

The result has 473,263 rows, one per ball in play. The full download takes about 130 MB of disk space.

The data belongs to MLB Advanced Media and is subject to [its terms of use](http://gdx.mlb.com/components/copyright.txt).

See [plan.md](plan.md) for the features, data split, models and evaluation.

---
Model training and results: will be updated

