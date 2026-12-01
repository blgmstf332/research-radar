"""Read-only API for precomputed experimental V6 expert predictions."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from fastapi import APIRouter, HTTPException

from src.ml.shap_explanations import explain_saved_v6

router = APIRouter(tags=["V6 experimental predictions"])
ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS_FILE = ROOT / "data/processed/v6_experts_2026_with2024_candidate.csv"


@router.get("/predictions/v6/{topic_id}")
def get_v6_prediction(topic_id: str):
    """Return a saved 2026 prediction; does not call OpenAlex or retrain."""
    if not PREDICTIONS_FILE.is_file():
        raise HTTPException(
            status_code=503,
            detail="V6 tahmin dosyasi bulunamadi. Once iki uzmani egitin.",
        )

    topic_id = topic_id.strip().upper()
    if len(topic_id) > 40 or not topic_id:
        raise HTTPException(status_code=400, detail="Gecersiz konu ID.")

    try:
        with PREDICTIONS_FILE.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if (row.get("topic_id") or "").strip().upper() != topic_id:
                    continue

                status = row.get("status") or "unknown"
                expert = row.get("expert") or None
                pred_text = (row.get("prediction") or "").strip()
                score_text = (row.get("score") or "").strip()

                prediction = int(pred_text) if pred_text else None
                score = float(score_text) if score_text else None

                if prediction is not None and prediction not in (0, 1):
                    raise ValueError("Invalid prediction")
                if score is not None and not (math.isfinite(score) and 0 <= score <= 1):
                    raise ValueError("Invalid score")
                if status != "experimental_prediction":
                    prediction, score, expert = None, None, None

                return {
                    "topic_id": topic_id,
                    "topic_name": row.get("topic_name") or None,
                    "feature_year": 2025,
                    "target_year": 2026,
                    "status": status,
                    "expert": expert,
                    "prediction": prediction,
                    "score": score,
                    "explanation": explain_saved_v6(topic_id, expert, score) if status == "experimental_prediction" and score is not None else None,
                    "score_calibrated": False,
                    "training_period": "2020-2024",
                    "model": "V6 two routed random forest experts",
                    "note": (
                        "Deneysel model skoru; gercek yukselis olasiligi degildir. "
                        "2025 ozellik dagilimi egitim yillarindan farklidir."
                    ),
                }
    except (OSError, csv.Error, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="V6 tahmin dosyasi okunamadi veya tutarsiz.",
        ) from exc

    raise HTTPException(status_code=404, detail="V6 konu tahmini bulunamadi.")
