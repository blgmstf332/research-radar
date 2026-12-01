r"""ResearchRadar V7 Keyword — 2024 features -> 2025 outcome diagnostic.

Place as: src/ml/keyword_2024_holdout.py
Run: .\.venv\Scripts\python.exe -m src.ml.keyword_2024_holdout

Reads V3 yearly Keyword counts, reuses V1 *exact* feature/label/model settings.
Trains on 2019-2023 labels only; validates on 2024 (2025 is label only).
No OpenAlex calls. No model / CSV / API / dashboard files changed.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from src.ml.keyword_ml_pilot_v1 import (
    FEATURES,
    MIN_PUBLICATIONS,
    features_and_targets,
    fit_model,
    read_source,
    results_row,
)


def main():
    print("=== RESEARCHRADAR V7 KEYWORD: 2024 -> 2025 DOGRULAMA ===")
    source = read_source()
    dataset = features_and_targets(source)
    allowed = (
        dataset[FEATURES].notna().all(axis=1)
        & dataset["target_strong_growth"].notna()
    )
    dataset = dataset.loc[allowed & dataset["year"].between(2019, 2024)].copy()
    dataset["target_strong_growth"] = dataset["target_strong_growth"].astype(int)

    train = dataset[dataset["year"].between(2019, 2023)].copy()
    val = dataset[dataset["year"] == 2024].copy()
    if train.empty or len(val) < 30:
        raise RuntimeError("2024 icin yeterli etiketli veri bulunamadi.")
    if train["target_strong_growth"].nunique() != 2 or val["target_strong_growth"].nunique() != 2:
        raise RuntimeError("Egitim ya da dogrulamada iki sinif birden yok.")
    if (train["year"] >= 2024).any():
        raise AssertionError("2024 yili egitimde kullanilmamali.")
    if (val["year"] != 2024).any():
        raise AssertionError("Dogrulama yalnizca 2024 olmali.")
    if (source["year"] == 2025).sum() != source["keyword_id"].nunique():
        raise AssertionError("2025 yayim sayilari eksik.")

    print(f"Kayitli Keyword: {source['keyword_id'].nunique()}")
    print(f"Egitim yillari: 2019-2023, n={len(train)}, pozitif={int(train['target_strong_growth'].sum())}")
    print(f"2024 dogrulama: n={len(val)}, pozitif={int(val['target_strong_growth'].sum())}")
    print(f"2024 gercek pozitif oran: %{100*val['target_strong_growth'].mean():.2f}")
    print(f"Etiket: yayin(t)>= {MIN_PUBLICATIONS}; buyume(t->t+1)>0 ve ayni yil uygun keyword medyani +5 puan")
    print("2025 yayim sayisi yalnizca 2024 gercek etiketini olusturmak icin kullanilir.")

    model = fit_model(train)
    rf_score = model.predict_proba(val[FEATURES])[:, 1]
    # Use exactly V1's validation-only rank baseline. Rank is formed only
    # from 2024 growth values; no 2025 publication data enters these scores.
    rank_score = val["growth_1y_pct"].rank(pct=True).to_numpy(dtype=float)
    report = pd.DataFrame([
        results_row(2024, val, rf_score, "RandomForest_0.50"),
        results_row(2024, val, rank_score, "PreviousGrowth_Rank"),
    ])
    print("\n=== AYNI 2024 VERISI: RF vs BASIT BUYUME SIRALAMASI ===")
    print(report.round(4).to_string(index=False))

    y = val["target_strong_growth"].to_numpy(dtype=int)
    p = (rf_score >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    print("\n=== RANDOM FOREST HATA ANALIZI ===")
    print(f"TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"Gercek yukselenlerden kacirilan: {fn}/{int(y.sum())}")
    print(f"Pozitif tahmin edilen: {int(p.sum())}/{len(p)} (%{100*p.mean():.2f})")
    top20 = np.argsort(-rf_score)[:20]
    print(f"Top20 isabet: {int(y[top20].sum())}/20")

    detailed = val[["keyword_id", "keyword_name", "sampling_band", "publication_count", "target_strong_growth"]].copy()
    detailed["score"] = rf_score
    detailed["prediction"] = p
    print("\n=== YAYIN HACMINE GORE BASARI ===")
    for band, part in detailed.groupby("sampling_band", sort=True):
        yy = part["target_strong_growth"].to_numpy(dtype=int)
        pp = part["prediction"].to_numpy(dtype=int)
        print(
            f"{band}: n={len(part)}, gercek_pozitif={int(yy.sum())}, "
            f"recall={recall_score(yy, pp, zero_division=0):.4f}, "
            f"precision={precision_score(yy, pp, zero_division=0):.4f}"
        )

    print("\n=== EN YUKSEK SKORLU ILK 10 KEYWORD (GERCEK ETIKETLERIYLE) ===")
    print(detailed.sort_values("score", ascending=False).head(10)[
        ["keyword_name", "score", "target_strong_growth"]
    ].round(4).to_string(index=False))
    print("\nDIKKAT: 2024 ilk kez bu deneyde olculdu; sonuca gore tekrar tekrar ayar yapmayalim.")
    print("Hedefli keyword secimi ve OpenAlex geriye donuk revizyonlari genellemeyi sinirlar.")
    print("OPENALEX ISTEGI YAPILMADI. MODEL, CSV, API, DASHBOARD DEGISTIRILMEDI.")


if __name__ == "__main__":
    main()
