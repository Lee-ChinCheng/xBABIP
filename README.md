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
## Why xBABIP, when xBA and xwOBA exist?

They answer different questions. xBA and xwOBA rate a batter's overall hitting. xBABIP asks one thing: how much of this batter's BABIP is luck?

| | xBA | xwOBA | xBABIP (this project) |
|---|---|---|---|
| Question | What should the batting average be? | What should the overall offensive value be? | What share of balls in play should be hits? |
| Strikeouts | Counted | Counted | Not counted |
| Walks | Not counted | Counted | Not counted |
| Home runs | Counted | Counted, with a high weight | Not counted |
| Spray angle | Not used | Not used | **Used** |

**What it adds**

- **It compares directly with BABIP.** A low batting average can come from strikeouts, a lack of home runs or bad luck on balls in play. xBA mixes the three; xBABIP isolates the last one.
- **It explains same-season BABIP better.** On 2026, R² was 0.62, against 0.48 for rescaled xBA. Nearly all of the advantage comes from spray angle: in a 2025 check without it, log loss was 0.394, close to 0.401 for rescaled xBA.
- **It says when a gap is meaningful.** A z-score shows whether the gap between BABIP and xBABIP is beyond normal variation, and small samples are pulled toward the league average, which suits rookies.

**What it does not do**

- **It does not replace xwOBA,** which is the better measure of how good a hitter is. Fly-ball hitters have the lowest xBABIP here, yet some of them, such as Cal Raleigh, are strong hitters because of their home runs.
- **It has not been shown to predict the future better than xBA.** The 60-day test below compares it only with the league average and with actual BABIP, and the gain was small. Spray angle helps explain hits that already happened; how much of that is a lasting skill has not been tested.
- **The idea is not new.** FanGraphs has published [xBABIP models](https://fantasy.fangraphs.com/introducing-the-newest-hitter-xbabip/) before. This one works ball by ball, uses only seasons since the 2023 shift restrictions, can be reproduced from public data, and is tested separately on rookies.

---
## Results

The model estimates how often each ball in play becomes a hit from six inputs: exit velocity, launch angle, spray angle, sprint speed, batter side and whether it was a bunt. A batter's xBABIP is the average over his balls in play. It never sees who the batter is, so it works the same way for rookies.

It was trained on 2023–2025 and scored once on 2026. R² compares xBABIP with actual BABIP for batters with at least 100 balls in play.

| Model | Log loss, every ball | R², all batters (398) | R², rookies (70) |
|---|---|---|---|
| League average | 0.602 | 0.00 | −0.07 |
| Season-level ridge regression | – | 0.43 | 0.52 |
| Savant xBA, rescaled to BABIP | 0.400 | 0.48 | 0.56 |
| Logistic regression with splines | 0.440 | 0.51 | 0.59 |
| **xBABIP (gradient boosting)** | **0.315** | **0.62** | **0.73** |

The 95% interval for xBABIP's R² is 0.55–0.68 for all batters and 0.56–0.82 for rookies.

**Predicting later BABIP is much harder.** Using the first 60 days of 2026 to predict the rest of the season, xBABIP pulled toward the league average had an error (RMSE) of .0345. Actual BABIP treated the same way had .0352, and the league average .0358. The gain is real in this test but small, and the same comparison on 2025 was not conclusive.

### What kind of hitter has what kind of BABIP?

![Actual BABIP and xBABIP by hitter type and by single traits](images/profiles.png)

| Hitter type | BABIP | xBABIP | Typical seasons, 2023–2025 | 2026 rookies |
|---|---|---|---|---|
| Line-drive hitters | .312 | .315 | George Springer 2025, Ian Happ 2023 | Carson Benge, Chase DeLauter |
| Pulled ground balls | .299 | .299 | Dansby Swanson 2024, Michael Harris II 2025 | JJ Wetherholt, Konnor Griffin |
| Fast, soft contact | .296 | .298 | Ceddanne Rafaela 2024, Ha-Seong Kim 2023 | Sam Antonacci, Justin Crawford |
| Slow runners | .285 | .278 | Josh Naylor 2023, Masataka Yoshida 2024 | TJ Rumfield, Sal Stewart |
| Fly-ball hitters | .277 | .277 | Cal Raleigh 2023, Taylor Ward 2025 | Kevin McGonigle, Kazuma Okamoto |

Line drives matter most: the third of batters who hit the most of them had a BABIP of .309, against .278 for the third who hit the fewest. The types come from clustering and are a summary, not natural categories. Each season here was predicted by a model trained on the other two.

![Average hit probability by exit velocity, launch angle, spray angle and sprint speed](images/feature_effects.png)
![Hit probability by launch angle with exit velocity and with spray angle](images/heatmaps.png)

### Example: Matt Shaw

As a rookie in 2025, Matt Shaw had a BABIP of .262. His batted balls were worth .323, the second-unluckiest result among 385 batters that year (z = −2.5). This uses a model trained only on 2023–2024.

His estimate for later was .305, because one season of xBABIP still has to be pulled toward the league average. In 2026 he had a BABIP of .267 on 135 balls in play, with an xBABIP of .290. Being unlucky does not guarantee a rebound, and his contact was also less valuable.

### 2026 rookies: luckiest and unluckiest

Rookies with at least 100 balls in play. Luck is BABIP minus xBABIP, after removing the model's league-wide error for the season. Only |z| above 1.5 counts as more than normal variation, so just two of the 70 qualify.

| Luckiest | BIP | BABIP | xBABIP | z | | Unluckiest | BIP | BABIP | xBABIP | z |
|---|---|---|---|---|---|---|---|---|---|---|
| **TJ Rumfield** | 447 | .331 | .291 | **+2.5** | | **Edwin Arroyo** | 111 | .297 | .369 | **−2.0** |
| Kevin McGonigle | 491 | .305 | .284 | +1.4 | | Drew Romo | 127 | .150 | .187 | −1.4 |
| Justin Foscue | 153 | .327 | .288 | +1.4 | | Braden Montgomery | 246 | .272 | .304 | −1.2 |
| Carter Jensen | 337 | .294 | .269 | +1.4 | | Brett Sullivan | 174 | .241 | .274 | −1.2 |
| Travis Bazzana | 332 | .286 | .263 | +1.2 | | Drew Gilbert | 261 | .268 | .296 | −1.2 |

Rumfield's luck may be partly his ballpark: 234 of his 447 balls in play came at Colorado's home park, and the model does not adjust for parks. He is also a slow runner, a group the model rates slightly too low (see below).

### Known limits

- **No ballpark or fielding adjustment.** Altitude, outfield size and the quality of the defense all end up in "luck".
- **Sprint speed counts for slightly too much.** The slowest third of batters beat their xBABIP by about .005 and the fastest third fell short by about .005. This was found after the 2026 test, so it is left for the next version.
- **Sprint speed is a full-season average,** so the 60-day test uses a little information from later in the season.
- **The model ran about .006 too high on 2025,** which missed the project's own calibration limit of .005. On 2026 the error was .0002.

---
## Data

The data is not included in this repository. Run these scripts from the repository root to download it and build the dataset (Python 3.11):

```bash
pip install pandas numpy requests pyarrow scikit-learn==1.2.2 joblib matplotlib

python src/download.py   # download raw data into data/raw/
python src/dataset.py    # build data/processed/bip.parquet
```

| Script | What it does |
|---|---|
| `src/download.py` | Downloads the 2023–2026 regular seasons: batted balls and sprint speed from [Baseball Savant](https://baseballsavant.mlb.com), and official hitting totals and debut dates from the MLB Stats API. Weeks already downloaded are skipped, so it can be re-run after an interruption. Use `--seasons 2025 2026` to download only some seasons; the rookie flag needs all of them. |
| `src/dataset.py` | Keeps balls in play (no home runs or sacrifice bunts), builds the model features and the hit label, and compares every batter's BABIP inputs with the official totals. |

The result has 473,263 rows, one per ball in play. The full download takes about 130 MB of disk space.

The data belongs to MLB Advanced Media and is subject to [its terms of use](http://gdx.mlb.com/components/copyright.txt).

Then train, evaluate and look up a batter. Everything runs on the CPU:

```bash
python src/train.py            # search settings on 2025
python src/train.py --final    # refit the frozen settings on 2023-2025
python src/evaluate.py         # score 2026; refuses to run a second time
python src/analyze.py          # hitter types and charts
python src/predict.py "Matt Shaw" --start 2025-01-01 --end 2025-12-31
```

See [plan.md](plan.md) (in Chinese) for the features, data split, rules and evaluation.
