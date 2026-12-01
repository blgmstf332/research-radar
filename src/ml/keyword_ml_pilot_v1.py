"""ResearchRadar - OpenAlex Keyword ML pilot (publication-count baseline).

Run from ResearchRadar root:
  .\\.venv\\Scripts\\python.exe -m src.ml.keyword_ml_pilot_v1

Inputs (read-only): data/samples/keyword_year_counts_v3_400.csv
Outputs (only new):
  data/processed/keyword_ml_pilot_v1_training.csv
  data/processed/keyword_ml_pilot_v1_metrics.csv
  data/processed/keyword_ml_pilot_v1_2023_predictions.csv

No API requests, no V5/V6 changes, no model saved. 2024 *feature* year is
withheld as a future holdout; 2025 counts are not labels in this experiment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/samples/keyword_year_counts_v3_400.csv"
OUTPUT = ROOT / "data/processed"
TRAIN_PATH = OUTPUT / "keyword_ml_pilot_v1_training.csv"
METRICS_PATH = OUTPUT / "keyword_ml_pilot_v1_metrics.csv"
DETAILS_PATH = OUTPUT / "keyword_ml_pilot_v1_2023_predictions.csv"
YEARS = set(range(2016, 2026))
MIN_PUBLICATIONS = 20  # At least 20 publications in year t to define robust growth label
FEATURES = [
    "publication_count", "log_publication_count", "growth_1y_pct",
    "growth_2y_pct", "growth_3y_pct", "growth_acceleration",
    "growth_stability",
]


def read_source():
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Kaynak CSV yok: {SOURCE}")
    df = pd.read_csv(SOURCE, dtype={"keyword_id": str}, encoding="utf-8-sig")
    required = {"keyword_id", "keyword_name", "sampling_band", "year", "publication_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV eksik kolonlar: {sorted(missing)}")
    if df["keyword_id"].isna().any() or df["keyword_id"].duplicated().all():
        raise ValueError("Keyword kimlikleri eksik veya tumu tekrarlaniyor")
    if df.duplicated(["keyword_id", "year"]).any():
        raise ValueError("Ayni keyword-yil birden fazla kez var")
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
    df["publication_count"] = pd.to_numeric(df["publication_count"], errors="raise")
    if df["publication_count"].isna().any() or (df["publication_count"] < 0).any():
        raise ValueError("Negatif veya eksik yayin sayisi")
    if not np.all(np.isclose(df["publication_count"], df["publication_count"].round())):
        raise ValueError("Yayin sayilari tam sayi olmali")
    if not df["year"].isin(YEARS).all():
        raise ValueError("Beklenmeyen yil bulundu")
    groups = df.groupby("keyword_id")
    bad = [k for k, part in groups if set(part["year"]) != YEARS or len(part) != 10]
    if bad:
        raise ValueError(f"10 yillik serisi eksik keyword sayisi: {len(bad)}")
    if "publication_types" in df.columns and not df["publication_types"].eq("article|preprint").all():
        raise ValueError("Beklenmeyen yayin turleri, V3 ile uyumsuz")
    return df.sort_values(["keyword_id", "year"]).reset_index(drop=True)


def safe_pct(new, old):
    return 100.0 * (new - old) / old.replace(0, np.nan)


def features_and_targets(df):
    df = df.copy()
    grouped = df.groupby("keyword_id", sort=False)["publication_count"]
    p1 = grouped.shift(1)
    p2 = grouped.shift(2)
    p3 = grouped.shift(3)
    df["log_publication_count"] = np.log1p(df["publication_count"])
    df["growth_1y_pct"] = safe_pct(df["publication_count"], p1).round(2)
    df["growth_2y_pct"] = safe_pct(df["publication_count"], p2).round(2)
    df["growth_3y_pct"] = safe_pct(df["publication_count"], p3).round(2)
    df["growth_acceleration"] = (
        df["growth_1y_pct"]
        - df.groupby("keyword_id", sort=False)["growth_1y_pct"].shift(1)
    ).round(2)
    df["growth_stability"] = df.groupby("keyword_id", sort=False)["growth_1y_pct"].transform(
        lambda x: x.rolling(3, min_periods=3).std(ddof=0)
    ).round(2)

    next_count = grouped.shift(-1)
    # Avoid unstable target labels on tiny denominators.
    eligible = df["publication_count"] >= MIN_PUBLICATIONS
    df["future_growth_pct"] = safe_pct(next_count, df["publication_count"])
    df.loc[~eligible, "future_growth_pct"] = np.nan
    # This is a *pilot operational definition*, NOT V6's domain median.
    # Median for each t is computed only from eligible keywords at t,
    # using their observed t+1 publication growth.
    df["year_median_future_growth"] = df.groupby("year")["future_growth_pct"].transform("median")
    valid_label = df["future_growth_pct"].notna() & df["year_median_future_growth"].notna()
    df["target_strong_growth"] = np.nan
    df.loc[valid_label, "target_strong_growth"] = (
        (df.loc[valid_label, "future_growth_pct"] > 0)
        & (df.loc[valid_label, "future_growth_pct"]
           >= df.loc[valid_label, "year_median_future_growth"] + 5)
    ).astype(int)
    return df.replace([np.inf, -np.inf], np.nan)


def fit_model(train):
    model = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=4,
        max_features=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[FEATURES], train["target_strong_growth"].astype(int))
    return model


def results_row(year, val, score, method):
    y = val["target_strong_growth"].astype(int).to_numpy()
    pred = (score >= 0.5).astype(int)
    topk = min(20, len(score))
    top20_precision = float(y[np.argsort(-score)[:topk]].mean())
    return dict(
        year=year,
        method=method,
        validation_rows=len(val),
        positive_rate=round(float(y.mean()), 4),
        predicted_positive_rate=round(float(pred.mean()), 4),
        macro_f1=round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
        recall=round(float(recall_score(y, pred, zero_division=0)), 4),
        precision=round(float(precision_score(y, pred, zero_division=0)), 4),
        average_precision=round(float(average_precision_score(y, score)), 4),
        precision_at_20=round(top20_precision, 4),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-pubs", type=int, default=MIN_PUBLICATIONS)
    args = parser.parse_args()
    if args.min_pubs != MIN_PUBLICATIONS:
        parser.error("Bu karsilastirmada taban yayin esigini sabit tutuyoruz: 20")

    raw = read_source()
    enriched = features_and_targets(raw)
    supervised = enriched[enriched["year"].between(2019, 2023)].copy()
    ok = supervised[FEATURES].notna().all(axis=1) & supervised["target_strong_growth"].notna()
    dataset = supervised.loc[ok].copy()
    dataset["target_strong_growth"] = dataset["target_strong_growth"].astype(int)

    print("=== RESEARCHRADAR KEYWORD ML PILOT V1 ===")
    print("Kayitli Keyword:", raw["keyword_id"].nunique())
    print("Ham keyword-yil:", len(raw))
    print("Etiketli ve eksiksiz 2019-2023 satiri:", len(dataset))
    print("Elenen 2019-2023 satiri:", len(supervised) - len(dataset))
    print("Gelecekteki buyume etiketi: >0 VE ayni yil eligible keyword medyanindan +5 yuzde puan")
    print("Etiket icin yil t yayin sayisi en az 20 olmali")
    print("NOT: Bu hedef V6'nin domain bazli hedefiyle AYNI DEGIL.")
    print("NOT: Keyword evreni secimi hedefli; tum Keywordlere genelleme iddiasi YOK.")
    print("NOT: Ayni makale birden cok Keyword'e girebilir.")

    by_year = dataset.groupby("year").agg(
        samples=("keyword_id", "size"),
        positive=("target_strong_growth", "sum"),
        positive_rate=("target_strong_growth", "mean"),
    )
    print("\n=== EGITIM SATIRLARI ===")
    print(by_year.round(4).to_string())
    if not set([2019, 2020, 2021, 2022, 2023]).issubset(by_year.index):
        raise ValueError("Gerekli yillardan birinde egitim verisi yok")

    scores = []
    details_2023 = None
    for year in (2021, 2022, 2023):
        train = dataset[dataset["year"] < year]
        val = dataset[dataset["year"] == year].copy()
        if len(train) < 80 or len(val) < 25 or train["target_strong_growth"].nunique() < 2 or val["target_strong_growth"].nunique() < 2:
            print(f"{year}: yetersiz egitim veya dogrulama verisi; yil ATLANDI")
            continue
        clf = fit_model(train)
        score = clf.predict_proba(val[FEATURES])[:, 1]
        scores.append(results_row(year, val, score, "RandomForest_0.50"))
        # Heuristic alternative ranking based on last year's growth, NOT a trained model.
        rank_score = val["growth_1y_pct"].rank(pct=True).to_numpy()
        rank_score = np.asarray(rank_score, dtype=float)
        scores.append(results_row(year, val, rank_score, "PreviousGrowth_Rank"))
        print(f"{year}: train={len(train)}, val={len(val)}, positives={int(val['target_strong_growth'].sum())}")
        if year == 2023:
            details_2023 = val[["keyword_id", "keyword_name", "sampling_band", "year", "publication_count", "target_strong_growth", "growth_1y_pct"]].copy()
            details_2023["model_score"] = score
            details_2023["model_prediction"] = (score >= 0.5).astype(int)
            print("\n2023 band bazinda RF sonuclari (yalnizca dogrulama):")
            for band, group in details_2023.groupby("sampling_band"):
                yt = group["target_strong_growth"].to_numpy()
                yp = group["model_prediction"].to_numpy()
                print(f" {band}: n={len(group)}, pozitif={int(yt.sum())}, recall={recall_score(yt, yp, zero_division=0):.3f}")

    if not scores:
        raise RuntimeError("Hicbir yil dogrulanamadi; veriler kontrol edilmeli")
    metrics = pd.DataFrame(scores)
    print("\n=== ZAMANSAL DOGRULAMA (2021-2023) ===")
    print(metrics.round(4).to_string(index=False))
    print("\n=== YONTEM ORTALAMALARI ===")
    print(metrics.groupby("method")[["macro_f1", "recall", "precision", "average_precision", "precision_at_20"]].mean().round(4).to_string())

    OUTPUT.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(TRAIN_PATH, index=False, encoding="utf-8-sig")
    metrics.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    if details_2023 is not None:
        details_2023.sort_values("model_score", ascending=False).to_csv(DETAILS_PATH, index=False, encoding="utf-8-sig")
    print("\nKaydedilen:", TRAIN_PATH)
    print("Kaydedilen:", METRICS_PATH)
    if details_2023 is not None:
        print("Kaydedilen:", DETAILS_PATH)
    print("2024 OZELLIK YILI DOGRULAMA ICIN SAKLANDI, BU DENEYDE KULLANILMADI.")
    print("MODELLER KAYDEDILMEDI. V5/V6, API, DASHBOARD DEGISTIRILMEDI.")
    print("2025 ICIN GELECEK ETIKETI URETILMEDI (2026 KESIN YAYIN SAYISI YOK).")


if __name__ == "__main__":
    main()
