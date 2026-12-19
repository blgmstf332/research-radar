"""Read-only API for precomputed experimental V6 expert predictions."""

from __future__ import annotations

import math
import psycopg

from fastapi import APIRouter, HTTPException

from src.api.repository import fetch_one
from src.ml.shap_explanations import explain_saved_v6


router = APIRouter(tags=["V6 experimental predictions"])


@router.get("/predictions/v6/{topic_id}")
def get_v6_prediction(topic_id: str):
    """Return a saved 2026 prediction; does not call OpenAlex or retrain."""

    topic_id = topic_id.strip().upper()

    if len(topic_id) > 40 or not topic_id:
        raise HTTPException(
            status_code=400,
            detail="Gecersiz konu ID."
        )

    try:
        row = fetch_one(
            """
            SELECT
                topic_id,
                topic_name,
                status,
                expert,
                prediction,
                score
            FROM public.topic_predictions_v6
            WHERE topic_id = %s
              AND year = 2025
              AND prediction_year = 2026
            """,
            (topic_id,)
        )

    except psycopg.Error as exc:
        raise HTTPException(
            status_code=503,
            detail="V6 tahmin verileri veritabanindan alinamadi."
        ) from exc

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="V6 konu tahmini bulunamadi."
        )

    try:
        status = row.get("status") or "unknown"
        expert = row.get("expert") or None

        prediction = (
            int(row["prediction"])
            if row["prediction"] is not None
            else None
        )

        score = (
            float(row["score"])
            if row["score"] is not None
            else None
        )

        if prediction is not None and prediction not in (0, 1):
            raise ValueError("Invalid prediction")

        if score is not None and not (
            math.isfinite(score) and 0 <= score <= 1
        ):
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
            "explanation": (
                explain_saved_v6(topic_id, expert, score)
                if status == "experimental_prediction"
                and score is not None
                else None
            ),
            "score_calibrated": False,
            "training_period": "2020-2024",
            "model": "V6 two routed random forest experts",
            "note": (
                "Deneysel model skoru; gercek yukselis olasiligi degildir. "
                "2025 ozellik dagilimi egitim yillarindan farklidir."
            ),
        }

    except (OSError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=500,
            detail="V6 tahmin verileri okunamadi veya tutarsiz."
        ) from exc