# xG Model — Expected Goals from Scratch

An expected goals (xG) model built step by step on StatsBomb's open event data, with the long-term goal of estimating xG directly from match video.

**xG** is the probability that a shot becomes a goal, based on the characteristics of that shot. A shot from the six-yard box might be 0.40 xG; a shot from 30 yards might be 0.03.

![xG map](figures/xg_harita.png)

## Current results (v2)

Trained on **Premier League 2015/16** (380 matches, 9,817 non-penalty shots). All scores use **5-fold cross-validation split by match**: every fold tests on matches the model has never seen, and the five scores are averaged.

| Model | Features | Log loss ↓ | AUC ↑ |
|---|---|---|---|
| v1 | distance, angle | 0.2790 | 0.735 |
| **v2 (this repo)** | v1 + body part, one-on-one, first time, under pressure, play pattern, shot type, technique, pressure × header | **0.2658** | **0.769** |
| StatsBomb xG (benchmark) | proprietary | 0.2529 | 0.797 |

v2 halves the log-loss gap to StatsBomb (0.026 → 0.013).

- **Log loss:** average penalty for each prediction; confident wrong predictions are punished heavily. Lower is better.
- **AUC:** the probability that the model ranks a random goal above a random non-goal. 0.5 = coin flip, 1.0 = perfect.

### What v2 learned

![v2 coefficients](figures/v2_katsayilar.png)

*Effect of each shot-context feature with distance and angle held fixed. Each bar is compared with a reference: foot, open play, normal technique, regular play.*

- **Headers look easier than they are.** Raw data shows headers score more often than footed shots (11.2% vs 9.0%), but only because they are taken much closer to goal (median 9.5 vs 21 yards). At the same distance, a header converts at roughly half the rate of a footed shot.
- **Pressure matters for headers, not for feet.** Within 9 yards, headers under pressure (contested aerial duels) score 12% vs 25% unpressured, while pressure barely changes footed shots. A pressure × distance interaction did not help. A pressure × header term captures the real effect; its score gain is within noise, so it is kept for interpretability rather than accuracy.
- **Direct free kicks beat open-play shots from the same spot.** Long-range open-play shots are often blocked; a free kick from the same distance is a cleaner strike.
- **Counter-attacks and one-on-ones** raise goal probability; **volleys and overhead kicks** lower it.
- Rare categories (fewer than 50 shots) are grouped as `Nadir` to avoid learning rules from a handful of shots.

## Roadmap

| Version | Goal | Status |
|---|---|---|
| v1 | Logistic regression with distance + angle | ✅ Done |
| v2 | Shot context: body part, shot type, technique, first time, one-on-one, under pressure, play pattern, pressure × header | ✅ Done |
| v3 | Freeze-frame features: goalkeeper position, defenders in the shooting lane, nearest defender distance | ⏳ Next |
| v4 | Gradient boosting (XGBoost), feature importance with SHAP | 🔜 |
| v5 | **Video → xG (semi-automatic):** pick the shot frame in a clip, click known pitch points, compute pitch coordinates via homography, return xG. Compare with public xG values (e.g. FotMob) | 🔜 |
| v6 | **Decision analysis:** for each shot, estimate the value of passing to a teammate instead (pass success probability × teammate's xG) | 🔜 |

## Project structure

```
xg-model/
├── src/
│   ├── sutlari_cek.py   # downloads all shots of PL 2015/16 into data/
│   ├── ilk_model.py     # v1 model: distance + angle, xG map
│   └── model_v2.py      # v2 model: shot context, 5-fold match CV, coefficient plot
├── figures/             # generated plots
├── data/                # downloaded data (not tracked in git)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python src/sutlari_cek.py   # ~5-10 minutes, creates data/pl_2015_16_shots.csv
python src/ilk_model.py     # trains v1, saves figures/xg_harita.png
python src/model_v2.py      # compares v1 vs v2 vs StatsBomb, saves figures/v2_katsayilar.png
```

## Data

Data provided by **StatsBomb (Hudl StatsBomb)** via the [StatsBomb Open Data](https://github.com/statsbomb/open-data) repository, used under the StatsBomb Public Data User Agreement for non-commercial purposes.
