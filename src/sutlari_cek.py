"""
Premier League 2015/16 - tüm şutları çekip data/ klasörüne CSV olarak kaydeder.
Kaynak: StatsBomb Open Data (https://github.com/statsbomb/open-data)

Çalıştırma (repo ana klasöründen):
    python src/sutlari_cek.py
"""
import warnings
from pathlib import Path

import pandas as pd
from statsbombpy import sb

warnings.filterwarnings("ignore")  # "kimlik doğrulama yok" uyarısını gizler

COMPETITION_ID = 2   # Premier League
SEASON_ID = 27       # 2015/2016
OUTPUT = Path("data/pl_2015_16_shots.csv")

# 1) Sezondaki tüm maçlar
matches = sb.matches(competition_id=COMPETITION_ID, season_id=SEASON_ID)
print(f"{len(matches)} maç bulundu.")

# 2) Her maçın event'lerini çek, sadece şutları tut
all_shots = []
for i, match_id in enumerate(matches["match_id"], start=1):
    events = sb.events(match_id=int(match_id))
    shots = events[events["type"] == "Shot"].copy()
    shots["match_id"] = match_id
    all_shots.append(shots)
    print(f"[{i}/{len(matches)}] maç {match_id}: {len(shots)} şut")

shots = pd.concat(all_shots, ignore_index=True)

# 3) İhtiyacımız olan kolonlar
cols = [
    "match_id", "minute", "team", "player",
    "location",            # şutun çekildiği yer [x, y]
    "shot_body_part",      # ayak / kafa
    "shot_type",           # açık oyun, penaltı, serbest vuruş...
    "shot_technique",
    "shot_first_time",
    "shot_one_on_one",
    "under_pressure",
    "play_pattern",
    "shot_outcome",        # Goal / Saved / Off T ...
    "shot_statsbomb_xg",   # StatsBomb'un kendi xG'si (karşılaştırma için)
]
shots = shots[[c for c in cols if c in shots.columns]]

OUTPUT.parent.mkdir(exist_ok=True)
shots.to_csv(OUTPUT, index=False)
print(f"\nBitti! Toplam {len(shots)} şut -> {OUTPUT}")
print(f"Gol sayısı: {(shots['shot_outcome'] == 'Goal').sum()}")
