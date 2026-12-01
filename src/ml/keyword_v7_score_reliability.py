r"""ResearchRadar V7 -- historical score reliability, WITHOUT fitting a new release model.

Install: src/ml/keyword_v7_score_reliability.py
Run (from project root):
    .\.venv\Scripts\python.exe -m src.ml.keyword_v7_score_reliability

Uses ONLY already collected V7 publication + citation feature CSVs. Performs
chronological, out-of-time validation with 2021, 2022, 2023 feature years.
Training for each year uses ONLY earlier feature years. Each validation label
is defined by the following year's publications, which are NEVER features.

Does not call OpenAlex, retrain the deployed 2026 model, edit API/dashboard,
change any V5/V6/V7 inputs, or use previously inspected 2024 validation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
)

from src.ml.keyword_ml_pilot_v1 import fit_model
from src.ml.keyword_v7_citations_compare import ALL_FEATURES, build_dataset

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "data" / "processed"
PREDICTIONS_CSV = OUTPUT_DIR / "keyword_v7_reliability_oof_2021_2023.csv"
BINS_CSV = OUTPUT_DIR / "keyword_v7_reliability_bins_2021_2023.csv"
SUMMARY_CSV = OUTPUT_DIR / "keyword_v7_reliability_years_2021_2023.csv"
YEARS = (2021, 2022, 2023)
BIN_EDGES = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=float)
BIN_LABELS = ["0.00-0.20", "0.20-0.40", "0.40-0.60", "0.60-0.80", "0.80-1.00"]


def score_bin(values: pd.Series) -> pd.Categorical:
    """Fixed, predeclared bins; score exactly 1 belongs in final interval."""
    a = np.asarray(values, dtype=float)
    if not np.isfinite(a).all() or (a < 0).any() or (a > 1).any():
        raise ValueError("RF skorlarinda aralik disi veya sonlu olmayan deger var.")
    # np.nextafter includes score == 1.0 in the final half-open interval.
    edges = BIN_EDGES.copy()
    edges[-1] = np.nextafter(1.0, 2.0)
    return pd.cut(a, bins=edges, labels=BIN_LABELS, right=False,
                  include_lowest=True, ordered=True)


def rolling_out_of_time(df: pd.DataFrame) -> pd.DataFrame:
    if not set(YEARS).issubset(set(df["year"])):
        raise ValueError("2021-2023 feature yillari mevcut degil.")
    cols = ["keyword_id", "keyword_name", "sampling_band", "year",
            "publication_count", "target_strong_growth"]
    results = []
    for year in YEARS:
        train = df.loc[df["year"] < year].copy()
        val = df.loc[df["year"] == year].copy()
        if train.empty or val.empty or train["target_strong_growth"].nunique() < 2:
            raise ValueError(f"{year}: gecmis egitim verisi veya iki sinif eksik")
        if not train["year"].lt(year).all() or not val["year"].eq(year).all():
            raise AssertionError("Zaman ayrimi hatasi")
        if train[ALL_FEATURES].isna().any().any() or val[ALL_FEATURES].isna().any().any():
            raise ValueError("Model girdilerinde eksik deger var")
        # Reuse the established V7 RF settings, and fit with the V7's 11 inputs.
        # fit_model first builds the established 7-feature RF; clone discards
        # learned state while preserving identical model hyperparameters.
        reference_rf = fit_model(train)
        model = clone(reference_rf)
        model.fit(train[ALL_FEATURES], train["target_strong_growth"].astype(int))
        positive_index = list(model.classes_).index(1)
        scores = model.predict_proba(val[ALL_FEATURES])[:, positive_index]
        part = val[cols].copy()
        part["actual_strong_growth"] = part["target_strong_growth"].astype(int)
        part = part.drop(columns=["target_strong_growth"])
        part["v7_score"] = scores
        part["score_bin"] = score_bin(part["v7_score"])
        part["predicted_strong_at_050"] = (part["v7_score"] >= .5).astype(int)
        results.append(part)
        print(f"{year}: egitim={len(train)}, dogrulama={len(val)}, "
              f"gercek_guclu_yukselis={int(part['actual_strong_growth'].sum())}")
    result = pd.concat(results, ignore_index=True)
    if result.duplicated(["keyword_id", "year"]).any():
        raise AssertionError("Tekrarlanan dogrulama keyword-yil kaydi")
    if set(result["year"]) != set(YEARS):
        raise AssertionError("Zaman gruplari eksik")
    return result


def bin_table(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in BIN_LABELS:
        d = pred.loc[pred["score_bin"] == label]
        n = len(d)
        pos = int(d["actual_strong_growth"].sum())
        # Absent bins remain explicitly absent; do not invent a zero rate.
        mean_score = float(d["v7_score"].mean()) if n else np.nan
        observed = pos / n if n else np.nan
        rows.append({
            "score_interval": label,
            "n_keyword_year": n,
            "actually_strong": pos,
            "actually_not_strong": n - pos,
            "empirical_strong_rate": observed,
            "mean_rf_score": mean_score,
            "rate_minus_score_pp": (observed - mean_score) * 100 if n else np.nan,
            "small_sample_warning": n < 30,
        })
    table = pd.DataFrame(rows)
    if table["n_keyword_year"].sum() != len(pred):
        raise AssertionError("Skor araliklarinda kayip kayit var")
    return table


def per_year_summary(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year in YEARS:
        d = pred.loc[pred["year"] == year]
        y = d["actual_strong_growth"].to_numpy(dtype=int)
        s = d["v7_score"].to_numpy(dtype=float)
        pred_binary = (s >= .5).astype(int)
        band = d.loc[d["score_bin"] == "0.20-0.40"]
        rows.append({
            "year": year,
            "n": len(d),
            "actual_strong": int(y.sum()),
            "base_rate": float(y.mean()),
            "precision_at_050": float(precision_score(y, pred_binary, zero_division=0)),
            "recall_at_050": float(recall_score(y, pred_binary, zero_division=0)),
            "average_precision": float(average_precision_score(y, s)),
            "brier_score": float(brier_score_loss(y, s)),
            "bin_020_040_n": len(band),
            "bin_020_040_observed_rate": (
                float(band["actual_strong_growth"].mean()) if len(band) else np.nan
            ),
        })
    return pd.DataFrame(rows)


def main() -> None:
    print("=== RESEARCHRADAR V7: SKOR GUVENILIRLIGI / TARIHSEL TEST ===")
    print("Yeni API istegi YOK. Model/arayuz degistirilmiyor.")
    print("Test: 2021-2023, yalnizca daha onceki yillarla egitim.")
    print("Hedef: ertesi yil pozitif buyume VE o yilin uygun Keyword medyanindan >=5 puan fazla buyume.")
    print("2024 daha once incelendigi icin BU analizde kullanilmaz.\n")

    data = build_dataset()
    predictions = rolling_out_of_time(data)
    table = bin_table(predictions)
    yearly = per_year_summary(predictions)
    base_rate = float(predictions["actual_strong_growth"].mean())
    base_n = len(predictions)
    print(f"\nToplam zaman-disinda dogrulama kaydi: {base_n}; "
          f"gercek guclu yukselis orani: %{base_rate*100:.2f}")
    print("\n=== SKOR ARALIGI -> GERCEKLESMIS YUKSELIS SIKLIGI ===")
    to_print = table[["score_interval", "n_keyword_year", "actually_strong",
                      "empirical_strong_rate", "mean_rf_score", "small_sample_warning"]].copy()
    for field in ("empirical_strong_rate", "mean_rf_score"):
        to_print[field] = to_print[field].map(lambda v: f"%{v*100:.1f}" if pd.notna(v) else "YOK")
    print(to_print.to_string(index=False))

    b = table.loc[table["score_interval"] == "0.20-0.40"].iloc[0]
    print("\n=== ANTHROPOLOGY (0.3116) ICIN ILGILI TARIHSEL ARALIK ===")
    if b["n_keyword_year"]:
        print(f"0.20-0.40: {int(b['actually_strong'])}/{int(b['n_keyword_year'])} "
              f"kayit guclu yukselmis (%{100*float(b['empirical_strong_rate']):.2f}).")
        print(f"Bu, Anthropology'nin yuzde olasiligi DEGIL; "
              f"2021-2023'te bu skor araligindaki gorulme sikligi.")
        if b["small_sample_warning"]:
            print("UYARI: Bu araliktaki ornek sayisi 30'dan az; oran cok oynak olabilir.")
    else:
        print("Bu skor araliginda gecmis dogrulama kaydi yok; oran tahmini yapilamaz.")

    print("\n=== YILLARA GORE KARAR KALITESI ===")
    print(yearly.round(4).to_string(index=False))
    for _, year in yearly.iterrows():
        if year["bin_020_040_n"] < 15:
            print(f"UYARI: {int(year['year'])} yilinda 0.20-0.40 grubunda "
                  f"yalnizca {int(year['bin_020_040_n'])} kayit var.")

    y = predictions["actual_strong_growth"].to_numpy(dtype=int)
    s = predictions["v7_score"].to_numpy(dtype=float)
    brier = float(brier_score_loss(y, s))
    naive_brier = float(brier_score_loss(y, np.full(len(y), base_rate)))
    ece = float((table["n_keyword_year"] *
                 (table["empirical_strong_rate"] - table["mean_rf_score"]).abs()
                 .fillna(0)).sum() / len(predictions))
    print("\n=== EK KONTROLLER (KALIBRE PROBABILITE IDDIASI YOK) ===")
    print(f"Brier: {brier:.4f}; sabit temel-oran referansi: {naive_brier:.4f} "
          "(dusuk iyi; score'un olasilik yorumu icin yalnizca tanisal).")
    print(f"5 sabit aralikla ECE: {ece:.4f} (kucuk iyi; sadece tanisal).")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(PREDICTIONS_CSV, index=False, encoding="utf-8-sig")
    table.to_csv(BINS_CSV, index=False, encoding="utf-8-sig")
    yearly.to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")
    print("\nDosyalar:")
    print(PREDICTIONS_CSV)
    print(BINS_CSV)
    print(SUMMARY_CSV)
    print("\nSINIRLAMALAR:")
    print("- Bu skorlar 2021-2023 icin gecmiste egitilmis 3 RF'den gelir; "
          "2026'da egitilen son modelle birebir ayni degildir.")
    print("- Ayni Keyword birden fazla dogrulama yilinda gorunebilir; "
          "kayitlar birbirinden tam bagimsiz degildir.")
    print("- 401 Keyword hedefli secildi; ozellikle dusuk hacimli ve yeni "
          "sorgulara bu oranlari otomatik uygulayamayiz.")
    print("- Gercek 2026 sonucu henuz yok; model skoru kalibre edilmis "
          "olasilik degildir.")
    print("- OpenAlex'in geriye donuk indeks/atif revizyonlari sinirlamadir.")
    print("MODELLER, API, DASHBOARD ve eski CSV'ler DEGISTIRILMEDI.")


if __name__ == "__main__":
    main()
