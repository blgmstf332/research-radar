r"""ResearchRadar V7: threshold/recall audit, without collecting new data.

Install in src/ml/keyword_v7_recall_audit.py and run:
  .\.venv\Scripts\python.exe -m src.ml.keyword_v7_recall_audit

Fits the already specified publication and publication+citation RF models.
Selects a single threshold using *only* out-of-time 2021-2023 predictions,
then reports 2024->2025 exploratory performance without adapting the threshold.
The 2024 period has already been viewed in earlier experiments; it is NOT a
pristine holdout. Does not persist models, overwrite existing outputs or change
V5/V6/API/dashboard. Does not call OpenAlex.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, fbeta_score,
    precision_score, recall_score,
)

from src.ml.keyword_ml_pilot_v1 import FEATURES as PUB_FEATURES, fit_model
from src.ml.keyword_v7_citations_compare import ALL_FEATURES, build_dataset

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "processed"
OUT_FILE = OUT_DIR / "keyword_v7_recall_threshold_audit.csv"
THRESHOLDS = np.arange(0.25, 0.6001, 0.025).round(3)


def metrics(y, score, threshold):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "n": len(y),
        "positives": int(y.sum()),
        "predicted_positive_rate": float(pred.mean()),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "average_precision": float(average_precision_score(y, score)),
        "precision_at_20": float(y[np.argsort(-score)[:min(20, len(y))]].mean()),
        "tp": int(tp), "fn": int(fn), "fp": int(fp), "tn": int(tn),
    }


def choose_threshold(past):
    rows = []
    for t in THRESHOLDS:
        rows.append(metrics(past["y"], past["cite_score"], t))
    grid = pd.DataFrame(rows)
    # Keep the alerts practical, i.e., not simply predict that all keywords rise.
    limited = grid[grid["predicted_positive_rate"] <= 0.65].copy()
    if limited.empty:
        limited = grid.copy()
        note = "Uyari: tahmin edilen pozitif orani %65 siniri saglanamadi."
    else:
        good = limited[limited["precision"] >= 0.40].copy()
        if good.empty:
            note = "2021-23'te precision >=%40 saglayan esik bulunamadi."
        else:
            limited = good
            note = "Secim: precision >=%40 ve pozitif tahmin <=%65; maksimum F2."
    best = limited.sort_values(["f2", "macro_f1", "threshold"],
                               ascending=[False, False, False]).iloc[0]
    return float(best["threshold"]), grid, note


def generate_predictions(df):
    result = []
    for year in (2021, 2022, 2023, 2024):
        train = df.loc[df["year"] < year]
        val = df.loc[df["year"] == year].copy()
        pub_model = fit_model(train)
        cite_model = clone(pub_model)
        cite_model.fit(train[ALL_FEATURES], train["target_strong_growth"].astype(int))
        val["y"] = val["target_strong_growth"].astype(int)
        val["pub_score"] = pub_model.predict_proba(val[PUB_FEATURES])[:, 1]
        val["cite_score"] = cite_model.predict_proba(val[ALL_FEATURES])[:, 1]
        if not np.isfinite(val[["pub_score", "cite_score"]]).all().all():
            raise ValueError("Tahmin skorlarinda NaN/sonsuzluk bulundu.")
        result.append(val[["keyword_id", "keyword_name", "sampling_band", "year",
                           "y", "pub_score", "cite_score"]])
        print(f"{year}: egitim={len(train)}, dogrulama={len(val)}, yukselen={val['y'].sum()}")
    return pd.concat(result, ignore_index=True)


def print_summary(label, y, score, threshold):
    d = metrics(y, score, threshold)
    print(
        f"{label:<27} esik={threshold:.3f} | "
        f"recall={d['recall']:.3f} precision={d['precision']:.3f} "
        f"macro_f1={d['macro_f1']:.3f} F2={d['f2']:.3f} "
        f"pozitif_tahmin={d['predicted_positive_rate']:.1%} | "
        f"TP={d['tp']} FN={d['fn']} FP={d['fp']} TN={d['tn']}"
    )
    return d


def main():
    print("=== RESEARCHRADAR V7: RECALL / KARAR ESIGI ANALIZI ===")
    print("Yeni OpenAlex istegi veya veri toplama YOK.")
    print("2024 donemi daha once goruldu: bagimsiz test iddiasi YOK.\n")
    df = build_dataset()
    scores = generate_predictions(df)
    past = scores.loc[scores["year"].between(2021, 2023)]
    future = scores.loc[scores["year"] == 2024]

    chosen, table, note = choose_threshold(past)
    print("\n=== 2021-2023: ATIFLI MODEL ICIN ESIGI SEC ===")
    print(note)
    print("Secilen karar esigi:", chosen)
    displayed = table[table["threshold"].isin([.3, .35, .4, .45, .5, chosen])]
    print(displayed[["threshold", "recall", "precision", "macro_f1", "f2",
                     "predicted_positive_rate"]].round(4).to_string(index=False))
    print("\n=== 2021-2023: TOPLU KARSILASTIRMA ===")
    print_summary("Atifsiz 0.50", past["y"], past["pub_score"], 0.50)
    print_summary("Atifli 0.50", past["y"], past["cite_score"], 0.50)
    print_summary("Atifli secilen esik", past["y"], past["cite_score"], chosen)

    print("\n=== 2024->2025: GORULMUS DONEMDE SABIT ESIGIN SONUCU ===")
    print_summary("Atifsiz 0.50", future["y"], future["pub_score"], 0.50)
    ref = print_summary("Atifli 0.50", future["y"], future["cite_score"], 0.50)
    tuned = print_summary("Atifli secilen esik", future["y"], future["cite_score"], chosen)
    print("2024 atifli Average Precision:", round(ref["average_precision"], 4),
          "(esikten BAGIMSIZ; esik degistirmek skorlari yeniden siralamaz)")
    print("2024 atifli Precision@20:", round(ref["precision_at_20"], 4),
          "(esikten BAGIMSIZ)")
    print("2024 ek yakalanan gercek yukselen:", tuned["tp"] - ref["tp"])
    print("2024 ek yanlis pozitif:", tuned["fp"] - ref["fp"])
    print("\n=== 2024: ATIFLI / SECILEN ESIK / HACIM GRUPLARI ===")
    for band, group in future.groupby("sampling_band"):
        d = metrics(group["y"], group["cite_score"], chosen)
        print(f"{band}: n={d['n']} yukselen={d['positives']} recall={d['recall']:.3f} precision={d['precision']:.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    print("\nEsik analizi CSV:", OUT_FILE)
    print("NOT: Esik dusurme daha fazla yukseleni yakalayabilir, ama daha cok yanlis alarm uretir.")
    print("NOT: Bu islem Average Precision / Precision@20 siralamasini IYILESTIRMEZ.")
    print("NOT: %50 sinirindeki RF skorunun kalibre edilmis olasilik oldugu varsayilmaz.")
    print("V5/V6, mevcut V7 CSV'leri, API ve dashboard DEGISTIRILMEDI.")


if __name__ == "__main__":
    main()
