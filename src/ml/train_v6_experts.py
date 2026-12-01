"""ResearchRadar V6: train two routed Random Forest experts and score 2025 topics.

Run from the project root:
    python -m src.ml.train_v6_experts

This module DOES NOT change the V5 model or the dashboard. It trains only on
2020-2023 labeled topic-years; 2024 is not used in this experiment.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.final_v5_model import FEATURES

FEATURE_COLUMNS = list(FEATURES) + ["domain_growth_percentile"]
TARGET = "target_hybrid_rise"
TRAIN_YEARS = (2020, 2021, 2022, 2023)
PREDICTION_YEAR = 2025
THRESHOLD = 0.5  # Original evaluation threshold, not optimized on 2024

TRAIN_PATH = ROOT / "data/processed/ml_training_v6_1500.csv"
INFERENCE_PATH = ROOT / "data/processed/topic_year_features_v4_1500_citations.csv"
MODEL_PATH = ROOT / "models/v6_experts_2026_experimental.joblib"
PREDICTIONS_PATH = ROOT / "data/processed/v6_experts_2026_predictions.csv"


def make_model() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        max_features=0.7,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def check_unique(df: pd.DataFrame, name: str) -> None:
    duplicates = df.duplicated(subset=["topic_id", "year"]).sum()
    if duplicates:
        raise ValueError(f"{name}: {duplicates} tekrarli (topic_id, year) kaydi var.")


def load_training() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_PATH, dtype={"topic_id": str})
    required = {"topic_id", "year", TARGET, "growth_3y_pct"} | set(FEATURE_COLUMNS)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Egitim dosyasinda eksik sutun: {missing}")

    df = df[df["year"].isin(TRAIN_YEARS)].copy()
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET]).copy()
    check_unique(df, "Egitim")

    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Etiketler yalnizca 0 ve 1 olmali.")
    if set(df["year"]) != set(TRAIN_YEARS):
        raise ValueError("2020-2023 egitim yillarindan biri eksik.")

    print(f"Egitim: {len(df)} satir (eksik ozellik nedeniyle elenen: {before - len(df)})")
    print(f"Pozitif sinif: {int(df[TARGET].sum())} / {len(df)} (%{100 * df[TARGET].mean():.2f})")
    return df


def load_inference() -> pd.DataFrame:
    df = pd.read_csv(INFERENCE_PATH, dtype={"topic_id": str})
    required = {"topic_id", "year", "domain", "growth_1y_pct", "growth_3y_pct"} | set(FEATURES)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"2025 veri dosyasinda eksik sutun: {missing}")

    df = df[df["year"] == PREDICTION_YEAR].copy()
    if df.empty:
        raise ValueError("2025 tahmin verisi bulunamadi.")
    check_unique(df, "2025 tahmin")

    # Contemporaneous domain ranking: do NOT use 2026 information or labels.
    df["domain_growth_percentile"] = (
        df.groupby("domain")["growth_1y_pct"].rank(pct=True, method="average")
    )
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return df


def train_experts(train: pd.DataFrame) -> dict:
    declining = train["growth_3y_pct"].lt(0)
    models = {}
    print("\n=== UZMANLARIN EGITIM DAGILIMI ===")
    for label, mask in (("declining", declining), ("other", ~declining)):
        group = train.loc[mask]
        positives = int(group[TARGET].sum())
        negatives = len(group) - positives
        print(f"{label}: {len(group)} satir, pozitif={positives}, negatif={negatives}")
        if min(positives, negatives) < 20:
            raise ValueError(f"{label}: iki siniftan birinde yeterli ornek yok.")
        model = make_model()
        model.fit(group[FEATURE_COLUMNS], group[TARGET])
        models[label] = model
    return models


def predict(models: dict, infer: pd.DataFrame) -> pd.DataFrame:
    output_cols = [col for col in ("topic_id", "topic_name", "domain", "field", "year", "growth_3y_pct") if col in infer.columns]
    output = infer[output_cols].copy()
    output["expert"] = ""
    output["score"] = np.nan
    output["prediction"] = pd.Series(pd.NA, index=output.index, dtype="Int64")
    output["status"] = "insufficient_features"

    complete = infer[FEATURE_COLUMNS].notna().all(axis=1)
    declining = infer["growth_3y_pct"].lt(0)

    for expert, mask in (("declining", complete & declining), ("other", complete & ~declining)):
        if not mask.any():
            continue
        scores = models[expert].predict_proba(infer.loc[mask, FEATURE_COLUMNS])[:, 1]
        output.loc[mask, "expert"] = expert
        output.loc[mask, "score"] = scores
        output.loc[mask, "prediction"] = (scores >= THRESHOLD).astype(int)
        output.loc[mask, "status"] = "experimental_prediction"

    return output.sort_values("topic_id").reset_index(drop=True)


def main() -> None:
    for path in (TRAIN_PATH, INFERENCE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Gerekli dosya bulunamadi: {path}")

    # Prevent accidental overwrite of experiments or any existing artifacts.
    for path in (MODEL_PATH, PREDICTIONS_PATH):
        if path.exists():
            raise FileExistsError(
                f"Mevcut cikti korunuyor: {path}. "
                "Yeniden egitmeden once dosya isimlerini degistirin."
            )

    print("=== RESEARCHRADAR V6 IKI UZMAN EGITIMI ===")
    train = load_training()
    infer = load_inference()

    train_rate = train["growth_3y_pct"].lt(0).mean()
    by_2023 = train.loc[train["year"].eq(2023), "growth_3y_pct"].lt(0).mean()
    valid_infer = infer[FEATURE_COLUMNS].notna().all(axis=1)
    infer_rate = infer.loc[valid_infer, "growth_3y_pct"].lt(0).mean()

    print("\n=== DAGILIM KONTROLU ===")
    print(f"Egitimde gerileyen oran: %{train_rate * 100:.2f}")
    print(f"2023 gerileyen oran: %{by_2023 * 100:.2f}")
    print(f"2025 gerileyen oran: %{infer_rate * 100:.2f}")
    if abs(by_2023 - infer_rate) >= 0.20:
        print("UYARI: 2023-2025 arasi buyuk dagilim degisimi var.")
        print("Bu tahminleri dogrulanmis veya kalibre olasilik olarak sunmayin.")

    models = train_experts(train)
    predictions = predict(models, infer)
    ok = predictions["status"].eq("experimental_prediction")

    print("\n=== 2026 TAHMIN OZETI (2025 VERILERI) ===")
    print(f"Toplam konu: {len(predictions)}")
    print(f"Tahmin uretilen: {int(ok.sum())}")
    print(f"Eksik ozellik nedeniyle tahminsiz: {int((~ok).sum())}")
    print(f"Gerileyen uzmana giden: {int(predictions['expert'].eq('declining').sum())}")
    print(f"Diger uzmana giden: {int(predictions['expert'].eq('other').sum())}")
    print(f"Modelin yukselen etiketi verdigi: {int(predictions['prediction'].eq(1).sum())}")

    if int(ok.sum()) != int(valid_infer.sum()):
        raise AssertionError("Eksiksiz kayit ve uretilen tahmin sayilari uyusmuyor.")

    # Write NEW versioned artifacts only; never overwrite V5.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)

    package = {
        "models": models,
        "features": FEATURE_COLUMNS,
        "threshold": THRESHOLD,
        "routing": "growth_3y_pct < 0 => declining, otherwise other",
        "train_years": list(TRAIN_YEARS),
        "feature_year": PREDICTION_YEAR,
        "target_year": 2026,
        "training_rows": len(train),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "experimental_not_calibrated",
    }
    joblib.dump(package, MODEL_PATH)
    predictions.to_csv(PREDICTIONS_PATH, index=False, encoding="utf-8-sig")

    print(f"\nModel paketi: {MODEL_PATH}")
    print(f"Konu tahminleri: {PREDICTIONS_PATH}")
    print("V5 MODELI VE DASHBOARD DEGISTIRILMEDI.")
    print("2024 TEST DONEMI BU EGITIME DAHIL EDILMEDI.")
    print("UYARI: Skorlar kalibre edilmis gercek olasilik degildir.")
    print("IKI UZMANLI SISTEM TEK MODELDEN BELIRGIN DAHA IYI DOGRULANMADI.")


if __name__ == "__main__":
    main()
