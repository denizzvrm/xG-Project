"""
xG modeli v2: mesafe + açı + şutun bağlamı
Veri: data/pl_2015_16_shots.csv  (Kaynak: StatsBomb Open Data)

v1 ile v2'yi 5-fold, maç bazında cross validation ile karşılaştırır
ve StatsBomb'un xG'siyle kıyaslar.

Çalıştırma (repo ana klasöründen):
    python src/model_v2.py
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import log_loss, roc_auc_score

DATA = Path("data/pl_2015_16_shots.csv")
FIGURE = Path("figures/v2_katsayilar.png")

GOAL_X, GOAL_Y, GOAL_WIDTH = 120, 40, 8   # StatsBomb sahası 120x80 yard
RARE_LIMIT = 50                           # 50 şuttan az kategori -> "Nadir"


def rare_to_group(s: pd.Series, limit: int = RARE_LIMIT) -> pd.Series:
    """Az görülen kategorileri tek bir 'Nadir' grubunda toplar."""
    s = s.fillna("Yok")
    counts = s.value_counts()
    return s.where(s.map(counts) >= limit, "Nadir")


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["shot_type"] != "Penalty"].copy()        # penaltılar ayrı ele alınır
    df["is_goal"] = (df["shot_outcome"] == "Goal").astype(int)

    # Konum -> mesafe ve açı
    loc = df["location"].apply(ast.literal_eval)
    df["x"], df["y"] = loc.str[0], loc.str[1]
    dx = GOAL_X - df["x"]
    dy = (df["y"] - GOAL_Y).abs()
    df["distance"] = np.sqrt(dx**2 + dy**2)
    df["angle"] = np.arctan2(GOAL_WIDTH * dx, dx**2 + dy**2 - (GOAL_WIDTH / 2) ** 2)

    # Vücut bölgesi: sol/sağ ayak birleşti (oyuncunun iyi ayağını bilmiyoruz)
    df["body_part"] = rare_to_group(
        df["shot_body_part"].replace({"Right Foot": "Foot", "Left Foot": "Foot"})
    )

    # Kategorik kolonlar (nadir kategoriler gruplanır)
    df["shot_kind"] = rare_to_group(df["shot_type"])         # açık oyun / serbest vuruş
    df["technique"] = rare_to_group(df["shot_technique"])    # normal / vole / ...
    df["pattern"] = rare_to_group(df["play_pattern"])        # kontra / korner / taç ...

    # Evet/hayır kolonları: StatsBomb sadece "evet"leri işaretlemiş, boşlar = hayır
    for col in ["shot_one_on_one", "shot_first_time", "under_pressure"]:
        df[col] = df[col].fillna(False).astype(int)

    # Etkileşim: baskı altındaki kafa vuruşu (hava topu mücadelesi)
    df["pressure_x_header"] = df["under_pressure"] * (df["body_part"] == "Head").astype(int)
    return df


FEATURES_V1 = ["distance", "angle"]
FEATURES_V2 = FEATURES_V1 + [
    "body_part", "shot_one_on_one", "shot_first_time", "under_pressure",
    "pattern", "shot_kind", "technique", "pressure_x_header",
]


# One-hot encoding'de her kategorik kolonun bir "referans" kategorisi düşürülür.
# Diğer kategorilerin katsayısı bu referansa GÖRE yorumlanır
# (ör. body_part_Head katsayısı = "ayak yerine kafa olsaydı" etkisi).
REFERENCE = {
    "body_part": "Foot",
    "shot_kind": "Open Play",
    "technique": "Normal",
    "pattern": "Regular Play",
}


def to_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Kategorik kolonları one-hot encoding ile 0/1 kolonlarına çevirir."""
    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    X = pd.get_dummies(df[features], columns=categorical).astype(float)
    reference_cols = [f"{col}_{REFERENCE[col]}" for col in categorical]
    return X.drop(columns=reference_cols)


def cross_validate(df: pd.DataFrame, features: list[str], n_splits: int = 5):
    """Maç bazında 5-fold CV: her turda farklı maçlar test olur, skorların ortalaması alınır."""
    X, y = to_matrix(df, features), df["is_goal"]
    scores = {"model_ll": [], "model_auc": [], "sb_ll": [], "sb_auc": []}
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups=df["match_id"]):
        model = LogisticRegression(max_iter=3000).fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = model.predict_proba(X.iloc[test_idx])[:, 1]
        y_test = y.iloc[test_idx]
        sb = df["shot_statsbomb_xg"].iloc[test_idx]
        scores["model_ll"].append(log_loss(y_test, pred))
        scores["model_auc"].append(roc_auc_score(y_test, pred))
        scores["sb_ll"].append(log_loss(y_test, sb))
        scores["sb_auc"].append(roc_auc_score(y_test, sb))
    return {k: np.mean(v) for k, v in scores.items()}


if __name__ == "__main__":
    df = prepare(pd.read_csv(DATA))
    print(f"Şut sayısı (penaltısız): {len(df)},  maç: {df['match_id'].nunique()}\n")

    v1 = cross_validate(df, FEATURES_V1)
    v2 = cross_validate(df, FEATURES_V2)

    print("--- 5-fold, maç bazında CV sonuçları ---")
    print(f"v1 (mesafe + açı) -> log loss: {v1['model_ll']:.4f}   AUC: {v1['model_auc']:.4f}")
    print(f"v2 (+ bağlam)     -> log loss: {v2['model_ll']:.4f}   AUC: {v2['model_auc']:.4f}")
    print(f"StatsBomb xG      -> log loss: {v2['sb_ll']:.4f}   AUC: {v2['sb_auc']:.4f}")

    # Son modeli tüm veriyle eğitip katsayılara bak
    # (feature'lar standartlaştırılmadığı için mesafe/açı katsayıları diğerleriyle
    #  doğrudan kıyaslanamaz; 0/1 kolonlar kendi aralarında kıyaslanabilir)
    X = to_matrix(df, FEATURES_V2)
    model = LogisticRegression(max_iter=3000).fit(X, df["is_goal"])
    coefs = pd.Series(model.coef_[0], index=X.columns)
    binary = coefs.drop(["distance", "angle"]).sort_values()

    print("\n--- 0/1 feature katsayıları (pozitif = gol ihtimalini artırır) ---")
    print(binary.round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 7))
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in binary]
    ax.barh(binary.index, binary.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Katsayı (log-odds)  —  sağ: gol ihtimali artar, sol: azalır")
    ax.set_title("xG modeli v2: şut bağlamının etkisi (mesafe ve açı sabitken)")
    plt.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    plt.savefig(FIGURE, dpi=150)
    print(f"\nGrafik kaydedildi -> {FIGURE}")
    plt.show()
