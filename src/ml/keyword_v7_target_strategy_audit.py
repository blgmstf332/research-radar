"""ResearchRadar V7 - diagnose the *prediction target*, without new data.

Install: src/ml/keyword_v7_target_strategy_audit.py
Run: .\\.venv\\Scripts\\python.exe -m src.ml.keyword_v7_target_strategy_audit

Fixed, preregistered pilot comparison on 2021-2023 chronological folds ONLY:
  - original relative 'strong growth' classification (same as existing V7)
  - absolute next-year publication growth >= 10% classification (candidate definition)
  - next-year growth regression, ranked by predicted growth (no fixed category)
  - simple previous-growth ranking baseline

Uses the EXISTING 401 Keyword yearly publication data and the 1987 citation
feature rows. All candidate models see the same folds and the same 11
publication/citation input features. New author/institution data NOT used.
The 2024 feature year is NOT used (already inspected in prior experiments).
No OpenAlex requests or changes to V5/V6/API/dashboard or prior CSV files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.ml.keyword_v7_citations_compare import ALL_FEATURES, build_dataset

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "processed"
METRICS_PATH = OUT_DIR / "keyword_v7_target_strategy_metrics.csv"
PREDICTIONS_PATH = OUT_DIR / "keyword_v7_target_strategy_predictions.csv"
YEARS = (2021, 2022, 2023)
ABS_GROWTH_THRESHOLD_PCT = 10.0  # illustrative hypothesis; NOT tuned to results
RF_PARAMS = dict(
    n_estimators=250,
    min_samples_leaf=4,
    max_features=0.8,
    random_state=42,
    n_jobs=-1,
)


def prepare_dataset(df):
    """Add alternative targets from observed next-year publication counts."""
    required = set(ALL_FEATURES) | {
        "keyword_id", "keyword_name", "sampling_band", "year",
        "publication_count", "future_growth_pct", "target_strong_growth",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Eksik temel kolonlar: {sorted(missing)}")
    d = df.loc[df["year"].between(2019, 2023)].copy()
    if d.duplicated(["keyword_id", "year"]).any():
        raise ValueError("Tekrarlanan keyword-yil kaydi mevcut")
    if len(d) < 200 or not set(range(2019, 2024)).issubset(set(d["year"])):
        raise ValueError("2019-2023 arasi egitim / dogrulama verisi eksik")
    if d[ALL_FEATURES + ["future_growth_pct", "target_strong_growth", "publication_count"]].isna().any().any():
        raise ValueError("Etiket veya ozelliklerde eksik deger var")
    numeric = d[ALL_FEATURES + ["future_growth_pct", "target_strong_growth", "publication_count"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Sonsuz veya sayisal olmayan deger bulundu")
    if (d["publication_count"] < 20).any():
        raise ValueError("Mevcut etiketle ayni hacim esigi (20 yayin) saglanmiyor")
    if not d["target_strong_growth"].isin([0, 1]).all():
        raise ValueError("Eski V7 sinif etiketi 0/1 olmali")
    if (d["future_growth_pct"] < -100.000001).any():
        raise ValueError("% -100'den kucuk yayin buyumesi olamaz")
    d["target_absolute_10"] = (d["future_growth_pct"] >= ABS_GROWTH_THRESHOLD_PCT).astype(int)
    d["target_any_growth"] = (d["future_growth_pct"] > 0).astype(int)

    # More numerically robust than directly regressing wildly varying percentages.
    # Exact log1p count difference; contains future outcomes for training LABEL ONLY.
    next_count = d["publication_count"] * (1.0 + d["future_growth_pct"] / 100.0)
    if (next_count < -1e-7).any():
        raise ValueError("Gelecek yil yayin sayilari negatif hesaplandi")
    d["future_log_count_change"] = np.log1p(np.maximum(0, next_count)) - np.log1p(d["publication_count"])
    return d


def classifier(X, y):
    model = RandomForestClassifier(**RF_PARAMS, class_weight="balanced")
    model.fit(X, y)
    return model


def regressor(X, y):
    model = RandomForestRegressor(**RF_PARAMS)
    model.fit(X, y)
    return model


def ranking_row(year, target_name, method, y, score):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    if not np.isfinite(score).all() or len(score) != len(y):
        raise ValueError("Siralamada gecersiz skorlar")
    topk = min(20, len(y))
    order = np.argsort(-score, kind="mergesort")
    return dict(
        year=year,
        target=target_name,
        method=method,
        n=len(y),
        actual_positive=int(y.sum()),
        positive_rate=float(y.mean()),
        average_precision=float(average_precision_score(y, score)),
        precision_at_20=float(y[order[:topk]].mean()),
        expected_random_p20=float(y.mean()),
        lift_at_20=float(y[order[:topk]].mean() / y.mean()) if y.mean() else float("nan"),
    )


def classification_row(year, method, y, score):
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(score) >= 0.5).astype(int)
    return dict(
        year=year,
        method=method,
        n=len(y),
        positives=int(y.sum()),
        predicted_positive_rate=float(pred.mean()),
        recall=float(recall_score(y, pred, zero_division=0)),
        precision=float(precision_score(y, pred, zero_division=0)),
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
    )


def evaluate(df):
    d = prepare_dataset(df)
    rankings, classifications, regression_rows, prediction_parts = [], [], [], []
    print("=== RESEARCHRADAR V7: HEDEF TANIMI / BUYUME TAHMINI ===")
    print(f"Etiketli kayit: {len(d)} | Keyword: {d['keyword_id'].nunique()}")
    print("Veriler: 11 ozellik (7 yayin + 4 atif). Yeni API istegi YOK.")
    print("2024/2025 sonucu daha once goruldu; bu deneyde HIC KULLANILMAZ.")
    print("Yeniden tanimlanan aday: gelecek yil >=%10 mutlak yayin artisi (2024'e gore ayarlanmadi).")
    print("Tum yontemler ayni Keyword-yil kayitlarini kullanir.\n")
    print("=== ESKI ve YENI HEDEF KAC POZITIF URETIYOR? ===")
    counts = d.groupby("year").agg(
        n=("keyword_id", "size"),
        old_strong=("target_strong_growth", "sum"),
        absolute_10=("target_absolute_10", "sum"),
        any_growth=("target_any_growth", "sum"),
    )
    print(counts.to_string())
    growing_but_not_strong = int(((d["target_any_growth"] == 1) & (d["target_strong_growth"] == 0)).sum())
    print(f"Buyudugu halde eski etikette negatif kalan 2019-23 kayitlari: {growing_but_not_strong}")

    for year in YEARS:
        tr = d.loc[d["year"] < year].copy()
        va = d.loc[d["year"] == year].copy()
        if len(tr) < 80 or len(va) < 25:
            raise RuntimeError(f"{year}: egitim/dogrulama kaydi yetersiz")
        for target in ("target_strong_growth", "target_absolute_10"):
            if tr[target].nunique() != 2 or va[target].nunique() != 2:
                raise RuntimeError(f"{year}: {target} icin iki sinif birden yok")
        Xtr = tr[ALL_FEATURES]
        Xva = va[ALL_FEATURES]
        # The classifiers train on different labels; no classifier is 'secretly'
        # trained on 2024 labels or on the validation year.
        old_rf = classifier(Xtr, tr["target_strong_growth"].astype(int))
        abs_rf = classifier(Xtr, tr["target_absolute_10"].astype(int))
        reg_rf = regressor(Xtr, tr["future_log_count_change"].to_numpy())
        old_score = old_rf.predict_proba(Xva)[:, list(old_rf.classes_).index(1)]
        abs_score = abs_rf.predict_proba(Xva)[:, list(abs_rf.classes_).index(1)]
        predicted_log_change = reg_rf.predict(Xva)
        # Back-transform log count change to the implied predicted growth percentage.
        # Individual keyword's CURRENT count is known at t, not future information.
        implied_next_count = np.exp(predicted_log_change) * (va["publication_count"].to_numpy() + 1) - 1
        predicted_growth_pct = 100 * (implied_next_count / va["publication_count"].to_numpy() - 1)
        last_growth_score = va["growth_1y_pct"].to_numpy(dtype=float)
        scorers = {
            "RF_Eski_Guclu_Sinif": old_score,
            "RF_Yeni_Mutlak10_Sinif": abs_score,
            "RF_Gelecek_Buyume_Regresyon": predicted_growth_pct,
            "Son_Yil_Buyume_Siralamasi": last_growth_score,
        }
        for target_name, target_col in (
            ("Eski_Guclu_Goreli", "target_strong_growth"),
            ("Yeni_Mutlak_10", "target_absolute_10"),
        ):
            y = va[target_col].to_numpy(dtype=int)
            for method, score in scorers.items():
                rankings.append(ranking_row(year, target_name, method, y, score))
        classifications.append(classification_row(year, "RF_Eski_Guclu_Sinif", va["target_strong_growth"], old_score))
        classifications.append(classification_row(year, "RF_Yeni_Mutlak10_Sinif", va["target_absolute_10"], abs_score))
        actual = va["future_growth_pct"].to_numpy(dtype=float)
        median_ae = float(np.median(np.abs(predicted_growth_pct - actual)))
        # Rank correlation (without requiring scipy); high values indicate better ranking.
        corr = float(pd.Series(predicted_growth_pct).corr(pd.Series(actual), method="spearman"))
        regression_rows.append(dict(year=year, n=len(va), median_abs_error_percentage_points=median_ae,
                                    growth_spearman=corr))
        detail = va[["keyword_id", "keyword_name", "sampling_band", "year", "publication_count",
                     "future_growth_pct", "target_strong_growth", "target_absolute_10", "target_any_growth"]].copy()
        detail["score_old_strong"] = old_score
        detail["score_absolute_10"] = abs_score
        detail["predicted_growth_pct"] = predicted_growth_pct
        detail["previous_growth_pct"] = last_growth_score
        prediction_parts.append(detail)
        print(f"{year}: egitim={len(tr)} | dogrulama={len(va)} | eski pozitif={int(va['target_strong_growth'].sum())} | yeni %10 pozitif={int(va['target_absolute_10'].sum())}")

    ranking_df = pd.DataFrame(rankings)
    classification_df = pd.DataFrame(classifications)
    regression_df = pd.DataFrame(regression_rows)
    predictions_df = pd.concat(prediction_parts, ignore_index=True)

    print("\n=== SIRALAMA: YILLARIN ORTALAMASI (2021-2023) ===")
    summary = ranking_df.groupby(["target", "method"])[
        ["average_precision", "precision_at_20", "lift_at_20"]
    ].mean().round(4)
    print(summary.to_string())
    print("\n=== SINIFLANDIRMA: HER MODEL KENDI HEDEFINE GORE (ESIK=0.50) ===")
    print(classification_df.groupby("method")[["recall", "precision", "macro_f1", "predicted_positive_rate"]].mean().round(4).to_string())
    print("NOT: Farkli etiketlerin Recall/Macro-F1 degerlerini dogrudan ayni olcek gibi karsilastirmayin.")
    print("\n=== GELECEK YIL BUYUMESININ REGRESYONU ===")
    print(regression_df.round(4).to_string(index=False))
    print("NOT: Siralama basarisi, % buyume tahmininin sayisal olarak dogru oldugu anlamina gelmez.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ranking_df.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig")
    predictions_df.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")
    print("\nSiralama metrikleri:", METRICS_PATH)
    print("2021-2023 tahminleri:", PREDICTIONS_PATH)
    print("SONUC: Hedef tanimini incelemek icin deney; V7'ye yeni model eklenmedi.")
    print("MODEL / API / DASHBOARD / V5 / V6 / ESKI CSV'ler DEGISTIRILMEDI.")
    print("2024 HEDEF YILI BU DENEYDE KULLANILMADI; dis test oldugu iddia edilmiyor.")
    return ranking_df, classification_df, regression_df, predictions_df


def main():
    df = build_dataset()
    evaluate(df)


if __name__ == "__main__":
    main()
