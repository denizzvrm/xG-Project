# xG Model — Expected Goals from Scratch

An expected goals (xG) model built step by step on StatsBomb's open event data, with the long-term goal of estimating xG directly from match video.

**xG** is the probability that a shot becomes a goal, based on the characteristics of that shot. A shot from the six-yard box might be 0.40 xG; a shot from 30 yards might be 0.03.

![xG map](figures/xg_harita.png)

## Current results (v1)

Trained on **Premier League 2015/16** (380 matches, 9,817 non-penalty shots). Train/test split is done **by match** (304 train / 76 test matches), so the model is always evaluated on matches it has never seen.

| Model | Features | Log loss ↓ | AUC ↑ |
|---|---|---|---|
| **v1 (this repo)** | distance, angle | 0.2906 | 0.721 |
| StatsBomb xG (benchmark) | proprietary | 0.2651 | 0.788 |

- **Log loss:** average penalty for each prediction; confident wrong predictions are punished heavily. Lower is better.
- **AUC:** the probability that the model ranks a random goal above a random non-goal. 0.5 = coin flip, 1.0 = perfect.

## Roadmap

| Version | Goal | Status |
|---|---|---|
| v1 | Logistic regression with distance + angle | ✅ Done |
| v2 | Shot context: body part, shot type, first time, one-on-one, under pressure, play pattern | ⏳ Next |
| v3 | Freeze-frame features: goalkeeper position, defenders in the shooting lane, nearest defender distance | 🔜 |
| v4 | Gradient boosting (XGBoost), feature importance with SHAP | 🔜 |
| v5 | **Video → xG (semi-automatic):** pick the shot frame in a clip, click known pitch points, compute pitch coordinates via homography, return xG. Compare with public xG values (e.g. FotMob) | 🔜 |
| v6 | **Decision analysis:** for each shot, estimate the value of passing to a teammate instead (pass success probability × teammate's xG) | 🔜 |

## Project structure

```
xg-model/
├── src/
│   ├── sutlari_cek.py   # downloads all shots of PL 2015/16 into data/
│   └── ilk_model.py     # v1 model: features, training, evaluation, xG map
├── figures/             # generated plots
├── data/                # downloaded data (not tracked in git)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python src/sutlari_cek.py   # ~5-10 minutes, creates data/pl_2015_16_shots.csv
python src/ilk_model.py     # trains v1, prints scores, saves figures/xg_harita.png
```

## Data

Data provided by **StatsBomb (Hudl StatsBomb)** via the [StatsBomb Open Data](https://github.com/statsbomb/open-data) repository, used under the StatsBomb Public Data User Agreement for non-commercial purposes.
