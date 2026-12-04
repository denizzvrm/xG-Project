"""
xG modeli v1: sadece mesafe + açı
Veri: data/pl_2015_16_shots.csv  (Kaynak: StatsBomb Open Data)

Çalıştırma (repo ana klasöründen):
    python src/ilk_model.py
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import log_loss, roc_auc_score

DATA = Path("data/pl_2015_16_shots.csv")
FIGURE = Path("figures/xg_harita.png")

GOAL_X, GOAL_Y, GOAL_WIDTH = 120, 40, 8   # StatsBomb sahası 120x80 yard, direkler y=36 ve y=44


def add_distance_angle(df: pd.DataFrame) -> pd.DataFrame:
    """x, y kolonlarından kaleye mesafe ve kalenin görünen açısını hesaplar."""
    dx = GOAL_X - df["x"]
    dy = (df["y"] - GOAL_Y).abs()
    df["distance"] = np.sqrt(dx**2 + dy**2)
    # Şut noktasından iki direğe çizilen çizgiler arasındaki açı (radyan)
    df["angle"] = np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - (GOAL_WIDTH / 2) ** 2)
    return df


# ---------------------------------------------------------------
# 1) Veriyi oku ve hazırla
# ---------------------------------------------------------------
df = pd.read_csv(DATA)

# Penaltıları çıkar: hepsi aynı noktadan atılır, ayrı ele alınır
df = df[df["shot_type"] != "Penalty"].copy()

# Hedef değişken: gol mü? (1 = gol, 0 = değil)
df["is_goal"] = (df["shot_outcome"] == "Goal").astype(int)

# location CSV'de "[94.5, 42.9]" diye yazı olarak duruyor -> sayılara çevir
loc = df["location"].apply(ast.literal_eval)
df["x"] = loc.str[0]
df["y"] = loc.str[1]

df = add_distance_angle(df)
print(f"Şut sayısı (penaltısız): {len(df)},  gol oranı: {df['is_goal'].mean():.3f}")

# ---------------------------------------------------------------
# 2) Eğitim / test ayır: MAÇ BAZINDA (%80 maç eğitim, %20 maç test)
#    Aynı maçın şutları hem eğitimde hem testte olmasın diye
# ---------------------------------------------------------------
features = ["distance", "angle"]
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(df, groups=df["match_id"]))
train, test = df.iloc[train_idx], df.iloc[test_idx]

print(f"Eğitim: {train['match_id'].nunique()} maç / {len(train)} şut")
print(f"Test:   {test['match_id'].nunique()} maç / {len(test)} şut")

# ---------------------------------------------------------------
# 3) Logistic regression modeli
# ---------------------------------------------------------------
model = LogisticRegression()
model.fit(train[features], train["is_goal"])
pred = model.predict_proba(test[features])[:, 1]   # her şut için gol olasılığı = xG

# ---------------------------------------------------------------
# 4) Değerlendirme: bizim model vs StatsBomb
#    log loss -> düşük olan iyi | AUC -> yüksek olan iyi
# ---------------------------------------------------------------
y_test, sb_test = test["is_goal"], test["shot_statsbomb_xg"]
print("\n--- Test sonuçları ---")
print(f"Bizim model (v1) -> log loss: {log_loss(y_test, pred):.4f}   AUC: {roc_auc_score(y_test, pred):.4f}")
print(f"StatsBomb xG     -> log loss: {log_loss(y_test, sb_test):.4f}   AUC: {roc_auc_score(y_test, sb_test):.4f}")
print(f"\nTestte gerçek gol: {y_test.sum()},  bizim xG toplamı: {pred.sum():.1f},  StatsBomb xG toplamı: {sb_test.sum():.1f}")

# ---------------------------------------------------------------
# 5) Görsel: sahanın her noktası için modelin xG tahmini
# ---------------------------------------------------------------
xs, ys = np.meshgrid(np.linspace(90, 120, 150), np.linspace(18, 62, 220))
grid = add_distance_angle(pd.DataFrame({"x": xs.ravel(), "y": ys.ravel()}))
xg_grid = model.predict_proba(grid[features])[:, 1].reshape(xs.shape)

fig, ax = plt.subplots(figsize=(7, 8))
im = ax.contourf(ys, xs, xg_grid, levels=20, cmap="viridis")
fig.colorbar(im, ax=ax, label="xG (gol olasılığı)")

ax.plot([18, 18, 62, 62], [120, 102, 102, 120], color="white")   # ceza sahası
ax.plot([30, 30, 50, 50], [120, 114, 114, 120], color="white")   # altıpas
ax.plot([36, 44], [120, 120], color="red", linewidth=4)          # kale

goals = df[df["is_goal"] == 1]
ax.scatter(goals["y"], goals["x"], s=6, color="orange", alpha=0.5, label="Goller")

ax.set_xlim(18, 62)
ax.set_ylim(90, 121)
ax.set_title("xG modeli v1 (mesafe + açı) - PL 2015/16")
ax.legend(loc="lower right")
ax.set_xticks([])
ax.set_yticks([])
plt.tight_layout()

FIGURE.parent.mkdir(exist_ok=True)
plt.savefig(FIGURE, dpi=150)
print(f"\nHarita kaydedildi -> {FIGURE}")
plt.show()
