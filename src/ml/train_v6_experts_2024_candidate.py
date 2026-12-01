"""ResearchRadar V6: add 2024 -> 2025 labelled examples, train a NEW candidate.

Run from the ResearchRadar project root:
    .\\.venv\\Scripts\\python.exe -m src.ml.train_v6_experts_2024_candidate

No original model, CSV or Streamlit/API file is modified.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from src.ml import train_v6_experts as original

ROOT = Path(__file__).resolve().parents[2]
FEATURE_COLUMNS = original.FEATURE_COLUMNS
TARGET = original.TARGET
SOURCE = original.INFERENCE_PATH
MODEL_OUT = ROOT / "models/v6_experts_2026_with2024_candidate.joblib"
PRED_OUT = ROOT / "data/processed/v6_experts_2026_with2024_candidate.csv"
OLD_PRED = original.PREDICTIONS_PATH


def build_2024_labels(source: pd.DataFrame) -> pd.DataFrame:
    """Labels from 2024 feature-year to 2025 target-year, on same V6 topic universe."""
    df24 = source.loc[source["year"].eq(2024)].copy()
    df25 = source.loc[source["year"].eq(2025), ["topic_id", "publication_count"]].copy()
    df25 = df25.rename(columns={"publication_count": "count_2025"})
    if len(df24) < 1450 or len(df25) < 1450:
        raise ValueError("2024/2025 konu verileri beklenenden az. Islem durduruldu.")
    original.check_unique(df24, "2024")
    original.check_unique(df25.assign(year=2025), "2025")
    df24["domain_growth_percentile"] = (
        df24.groupby("domain")["growth_1y_pct"].rank(pct=True, method="average")
    )
    joined = df24.merge(df25, on="topic_id", how="inner", validate="one_to_one")
    for col in FEATURE_COLUMNS + ["publication_count", "count_2025"]:
        joined[col] = pd.to_numeric(joined[col], errors="coerce")
    joined[FEATURE_COLUMNS] = joined[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    denominator = joined["publication_count"].where(joined["publication_count"] > 0)
    joined["future_growth"] = (
        (joined["count_2025"] - joined["publication_count"]) / denominator * 100
    ).replace([np.inf, -np.inf], np.nan)
    # Domain medians must use all eligible 2024 topics, before filtering ML features.
    joined["domain_median"] = (
        joined.groupby("domain")["future_growth"].transform("median")
    )
    eligible = joined.dropna(subset=FEATURE_COLUMNS + ["future_growth", "domain_median"]).copy()
    eligible[TARGET] = (
        (eligible["future_growth"] > 0)
        & (eligible["future_growth"] >= eligible["domain_median"] + 5)
    ).astype(int)
    if len(eligible) < 1400:
        raise ValueError(f"2024 etiketli kullanilabilir satir cok az: {len(eligible)}")
    if eligible[TARGET].nunique() != 2:
        raise ValueError("2024 etiketleri iki sinifi icermiyor.")
    if eligible["year"].nunique() != 1 or eligible["year"].iloc[0] != 2024:
        raise ValueError("Yanlis yil etiketlendi.")
    print("\n=== 2024 OZELLIKLERI -> 2025 GERCEK ETIKETLER ===")
    print("Kullanilabilir konu:", len(eligible))
    print("Pozitif:", int(eligible[TARGET].sum()), f"(%{100*eligible[TARGET].mean():.2f})")
    print(f"2024 gerileyen oran: %{100 * eligible['growth_3y_pct'].lt(0).mean():.2f}")
    return eligible


def compare(old: pd.DataFrame, new: pd.DataFrame) -> None:
    old = old.loc[old["status"].eq("experimental_prediction"), ["topic_id", "prediction", "score", "expert"]]
    new = new.loc[new["status"].eq("experimental_prediction"), ["topic_id", "prediction", "score", "expert"]]
    comp = old.merge(new, on="topic_id", suffixes=("_old", "_new"), validate="one_to_one")
    if len(comp) != len(old) or len(comp) != len(new):
        raise ValueError("Eski ve yeni tahminlerde konu sayilari farkli. Karistirma yapilmadi.")
    print("\n=== 2026 TAHMINLERI: ONCEKI vs 2024 EKLENMIS ADAY ===")
    print("Karsilastirilan konu:", len(comp))
    for label in ("old", "new"):
        p = pd.to_numeric(comp[f"prediction_{label}"])
        print(f"{label}: pozitif={int(p.sum())}/{len(comp)} (%{100*p.mean():.2f}), medyan_skor={comp[f'score_{label}'].median():.4f}")
    a = pd.to_numeric(comp["prediction_old"])
    b = pd.to_numeric(comp["prediction_new"])
    print("0 -> 1 degisen:", int(((a == 0) & (b == 1)).sum()))
    print("1 -> 0 degisen:", int(((a == 1) & (b == 0)).sum()))
    print("Ayni kalan:", int((a == b).sum()))
    print("\n=== YENI ADAYIN UZMAN BAZLI CIKTISI ===")
    for expert, group in comp.groupby("expert_new"):
        pred = pd.to_numeric(group["prediction_new"])
        print(f"{expert}: n={len(group)}, pozitif={int(pred.sum())} (%{100*pred.mean():.2f}), medyan_skor={group['score_new'].median():.4f}")
    print("\nNOT: Gercek 2026 etiketleri bilinmediginden performans artisi iddia edilemez.")


def main() -> None:
    for p in (MODEL_OUT, PRED_OUT):
        if p.exists():
            raise FileExistsError(f"Mevcut aday korunuyor; uzerine yazilmadi: {p}")
    for p in (SOURCE, original.TRAIN_PATH, OLD_PRED):
        if not p.is_file():
            raise FileNotFoundError(f"Gerekli girdi bulunamadi: {p}")

    source = pd.read_csv(SOURCE, dtype={"topic_id": str})
    earlier = original.load_training()  # 2020-2023, original labels and features
    extra = build_2024_labels(source)
    training = pd.concat([earlier, extra], ignore_index=True)
    original.check_unique(training, "2020-2024")
    print("\n=== GENISLETILMIS EGITIM ===")
    print("Egitim yillari:", sorted(training["year"].unique().tolist()))
    print("Toplam egitim satiri:", len(training))
    print("Toplam pozitif:", int(training[TARGET].sum()))

    experts = original.train_experts(training)
    inference = original.load_inference()
    predictions = original.predict(experts, inference)
    old = pd.read_csv(OLD_PRED, dtype={"topic_id": str})
    compare(old, predictions)

    package = {
        "models": experts,
        "features": FEATURE_COLUMNS,
        "threshold": original.THRESHOLD,
        "routing": "growth_3y_pct < 0 => declining, otherwise other",
        "train_years": [2020, 2021, 2022, 2023, 2024],
        "feature_year": 2025,
        "target_year": 2026,
        "training_rows": len(training),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "experimental_not_calibrated_new_2024_labels",
        "notes": "2024 feature-year / 2025 outcome labels added. 2024 no longer an independent validation set."
    }
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    PRED_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(package, MODEL_OUT)
    predictions.to_csv(PRED_OUT, index=False, encoding="utf-8-sig")
    print("\n=== DOSYALAR KAYDEDILDI ===")
    print("Yeni aday model:", MODEL_OUT)
    print("Yeni aday tahminleri:", PRED_OUT)
    print("ESKI V6, V5, API VE DASHBOARD DEGISTIRILMEDI.")
    print("YENI ADAY HENUZ PERFORMANS ARTISI OLARAK DOGRULANMADI.")


if __name__ == "__main__":
    main()
