r"""ResearchRadar V7: controlled comparison of publication vs publication+citation features.

Place at: src/ml/keyword_v7_citations_compare.py
Run from project root:
    .\.venv\Scripts\python.exe -m src.ml.keyword_v7_citations_compare

Reads existing V3 year counts and existing V7 citation features. Does NOT call
OpenAlex, change V5/V6, overwrite pilot CSVs, save/deploy a model, or change API.

2021-2023: chronological rolling validation; 2024 -> 2025: separately
reported prior-inspected holdout. RF hyperparameters and threshold match V7 V1.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.ml.keyword_ml_pilot_v1 import (
    FEATURES as BASE_FEATURES,
    MIN_PUBLICATIONS,
    features_and_targets,
    fit_model,
    read_source,
    results_row,
)

ROOT = Path(__file__).resolve().parents[2]
CITATION_CSV = ROOT / "data" / "processed" / "keyword_citation_features_v7.csv"
RESULT_DIR = ROOT / "data" / "processed"
METRICS_CSV = RESULT_DIR / "keyword_v7_citation_comparison_metrics.csv"
PREDICTIONS_CSV = RESULT_DIR / "keyword_v7_citation_comparison_2024.csv"

CITATION_FEATURES = [
    "citation_sample_size",
    "citation_velocity_1y",
    "citation_velocity_median",
    "early_citation_mean",
]
ALL_FEATURES = list(BASE_FEATURES) + CITATION_FEATURES
KEYS = ["keyword_id", "year"]
SOURCE_METHOD = "v7_keyword_tminus1_cohort_article_preprint_80_v1"


def build_dataset():
    source = read_source()
    enriched = features_and_targets(source)
    mask = (
        enriched["year"].between(2019, 2024)
        & enriched[BASE_FEATURES].notna().all(axis=1)
        & enriched["target_strong_growth"].notna()
        & enriched["publication_count"].ge(MIN_PUBLICATIONS)
    )
    pub = enriched.loc[mask].copy()
    if pub.duplicated(KEYS).any():
        raise ValueError("Temel yayim tablosunda keyword-yil tekrari var.")

    if not CITATION_CSV.is_file():
        raise FileNotFoundError(f"Atif CSV bulunamadi: {CITATION_CSV}")
    cite = pd.read_csv(CITATION_CSV, dtype={"keyword_id": str}, encoding="utf-8-sig")
    required = set(KEYS + CITATION_FEATURES + [
        "publication_count", "citation_works_sampled", "citation_source_method"
    ])
    missing_cols = required - set(cite.columns)
    if missing_cols:
        raise ValueError(f"Atif CSV eksik kolonlar: {sorted(missing_cols)}")
    if cite.duplicated(KEYS).any():
        raise ValueError("Atif CSV'sinde ayni keyword-yil birden fazla mevcut.")
    if cite["keyword_id"].isna().any() or cite["year"].isna().any():
        raise ValueError("Atif CSV kimlik veya yil alanlari bos.")
    cite["year"] = pd.to_numeric(cite["year"], errors="raise").astype(int)
    if not cite["citation_source_method"].eq(SOURCE_METHOD).all():
        raise ValueError("Beklenmeyen atif toplama yontemi bulundu; orneklemler karisik olabilir.")

    key_pub = pd.MultiIndex.from_frame(pub[KEYS])
    key_cite = pd.MultiIndex.from_frame(cite[KEYS])
    not_found = key_pub.difference(key_cite)
    unexpected = key_cite.difference(key_pub)
    if len(not_found) or len(unexpected):
        raise ValueError(
            f"Eslestirme tamamlanmadi. Eksik atif kaydi={len(not_found)} "
            f"(ornek={list(not_found[:3])}), "
            f"fazladan atif kaydi={len(unexpected)} "
            f"(ornek={list(unexpected[:3])})."
        )

    cite = cite.copy()
    for col in CITATION_FEATURES + ["citation_works_sampled", "publication_count"]:
        cite[col] = pd.to_numeric(cite[col], errors="raise")
    if cite[CITATION_FEATURES].isna().any().any():
        raise ValueError("Atif ozelliklerinde NaN var; eksik deger gizlice doldurulmayacak.")
    if not np.isfinite(cite[CITATION_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Atif ozelliklerinde sonsuzluk var.")
    if (cite[CITATION_FEATURES] < 0).any().any():
        raise ValueError("Negatif atif ozelligi bulundu.")
    if (cite["citation_sample_size"] < 1).any():
        raise ValueError("Atif ornegi bos satirlar var; bu deney tam orneklem gerektiriyor.")
    if (cite["citation_sample_size"] > cite["citation_works_sampled"]).any():
        raise ValueError("Atif ornegi toplam eser sayisindan buyuk olamaz.")
    if (cite["citation_works_sampled"] > 80).any():
        raise ValueError("80 makalelik orneklem siniri asildi.")

    merged = pub.merge(
        cite[KEYS + ["publication_count"] + CITATION_FEATURES],
        on=KEYS, how="left", validate="one_to_one", sort=False,
        suffixes=("", "_citation_csv"),
    )
    if len(merged) != len(pub):
        raise AssertionError("Eslestirme yayin tablosunun satir sayisini degistirdi.")
    if not np.array_equal(
        merged["publication_count"].to_numpy(dtype=float),
        merged["publication_count_citation_csv"].to_numpy(dtype=float),
    ):
        raise ValueError("Atif ve yayim kaynaklarindaki yayin sayilari uyusmuyor.")
    merged = merged.drop(columns=["publication_count_citation_csv"])
    if merged[ALL_FEATURES].isna().any().any():
        raise ValueError("Model girdilerinde eksik ozellik var.")
    merged["target_strong_growth"] = merged["target_strong_growth"].astype(int)
    by_year = merged.groupby("year").size()
    required_years = {2019, 2020, 2021, 2022, 2023, 2024}
    if set(by_year.index) != required_years:
        raise ValueError(f"Eksik veya fazla egitim yili: {by_year.to_dict()}")
    return merged


def model_comparison(dataset):
    rows = []
    holdout_detail = None
    for val_year in (2021, 2022, 2023, 2024):
        train = dataset.loc[dataset["year"] < val_year]
        val = dataset.loc[dataset["year"] == val_year].copy()
        if train["target_strong_growth"].nunique() != 2 or val["target_strong_growth"].nunique() != 2:
            raise ValueError(f"{val_year}: iki sinif da gerekli.")
        if not (train["year"] < val_year).all():
            raise AssertionError("Gelecek yil train'e karisti.")

        # Keep every RF setting identical to V7 V1; only add four features.
        baseline = fit_model(train)
        extended = clone(baseline)
        extended.fit(train[ALL_FEATURES], train["target_strong_growth"].astype(int))

        baseline_score = baseline.predict_proba(val[BASE_FEATURES])[:, 1]
        extended_score = extended.predict_proba(val[ALL_FEATURES])[:, 1]
        rows.extend([
            results_row(val_year, val, baseline_score, "RF_Yayin"),
            results_row(val_year, val, extended_score, "RF_Yayin_Atif"),
        ])
        print(
            f"{val_year}: train={len(train)}, dogrulama={len(val)}, "
            f"gercek_yukselen={int(val['target_strong_growth'].sum())}"
        )
        if val_year == 2024:
            holdout_detail = val[[
                "keyword_id", "keyword_name", "sampling_band", "year",
                "publication_count", "target_strong_growth",
            ]].copy()
            holdout_detail["yayin_model_skoru"] = baseline_score
            holdout_detail["yayin_atif_model_skoru"] = extended_score
            holdout_detail["yayin_model_tahmini"] = (baseline_score >= 0.50).astype(int)
            holdout_detail["yayin_atif_model_tahmini"] = (extended_score >= 0.50).astype(int)
            # Diagnostic only; impurity importance does not establish causation.
            cite_importance = float(extended.feature_importances_[-len(CITATION_FEATURES):].sum())
            print(f"2024 atif ozelliklerinin toplam RF impurity onemi: {cite_importance:.3f} (nedensellik degil)")
    return pd.DataFrame(rows), holdout_detail


def main():
    print("=== RESEARCHRADAR V7: YAYIN vs YAYIN + ATIF ===")
    df = build_dataset()
    print(f"Toplam eslesen egitim/dogrulama kaydi: {len(df)}")
    print(f"Atifli feature sayisi: {len(ALL_FEATURES)} (yayin={len(BASE_FEATURES)}, atif={len(CITATION_FEATURES)})")
    print("Yillar:", df.groupby("year").size().to_dict())
    print("Ayni keyword-yil kayitlari, ayni etiket, ayni RF ayarlari ve 0.50 esigi kullanilir.")
    print("2025 yayin sayilari SADECE 2024 hedef etiketi icindir; atiflarda kullanilmaz.")
    metrics, holdout = model_comparison(df)

    cols = ["year", "method", "validation_rows", "positive_rate", "macro_f1",
            "recall", "precision", "average_precision", "precision_at_20"]
    print("\n=== ZAMANSAL DOGRULAMA: 2021-2023 ===")
    print(metrics.loc[metrics["year"] < 2024, cols].round(4).to_string(index=False))
    means = metrics.loc[metrics["year"] < 2024].groupby("method")[
        ["macro_f1", "recall", "precision", "average_precision", "precision_at_20"]
    ].mean()
    print("\n=== 2021-2023 ORTALAMALARI ===")
    print(means.round(4).to_string())
    print("\n=== 2024 -> 2025: DAHA ONCE SONUCU GORULEN DONEM ===")
    print(metrics.loc[metrics["year"] == 2024, cols].round(4).to_string(index=False))
    r_base = metrics.loc[(metrics["year"] == 2024) & (metrics["method"] == "RF_Yayin")].iloc[0]
    r_cite = metrics.loc[(metrics["year"] == 2024) & (metrics["method"] == "RF_Yayin_Atif")].iloc[0]
    print("\n=== 2024 ATIF KATKISI (YENI - ESKI) ===")
    for metric in ("macro_f1", "recall", "precision", "average_precision", "precision_at_20"):
        delta = float(r_cite[metric] - r_base[metric])
        print(f"{metric}: {delta:+.4f} ({delta*100:+.2f} yuzde puan)")

    expected_base = {"macro_f1": 0.5326, "recall": 0.4524,
                     "average_precision": 0.5120, "precision_at_20": 0.55}
    for metric, expected in expected_base.items():
        if abs(float(r_base[metric]) - expected) > 0.00015:
            print(f"UYARI: Onceki 2024 baz sonucu {metric}={expected:.4f}, "
                  f"simdi={float(r_base[metric]):.4f}; kaynak veri/kod degismis olabilir.")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_CSV, index=False, encoding="utf-8-sig")
    if holdout is not None:
        holdout.sort_values("yayin_atif_model_skoru", ascending=False).to_csv(
            PREDICTIONS_CSV, index=False, encoding="utf-8-sig"
        )
    print("\nMetrikler kaydedildi:", METRICS_CSV)
    print("2024 karsilastirma kayitlari:", PREDICTIONS_CSV)
    print("NOT: 2024 sonuclari daha once incelendi; artik tamamen bagimsiz test degil.")
    print("NOT: OpenAlex'in geriye donuk atif/indeks revizyonlari ve bugunki retraction durumu")
    print("     gercek bir tarihsel snapshot olmadigindan kusursuz tarihsel test sayilmaz.")
    print("NOT: Atiflar orneklemden gelir; 401 Keyword tum OpenAlex'i temsil etmez.")
    print("MODEL KAYDEDILMEDI. API, DASHBOARD ve V5/V6 DEGISTIRILMEDI.")


if __name__ == "__main__":
    main()
