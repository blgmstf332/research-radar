"""V6 experimental inference for a NEW, exact OpenAlex Topic (not keywords)."""
from __future__ import annotations

from functools import lru_cache
import math
import re

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import APIRouter, HTTPException, Query

from src.ingestion.researchradar_new_topic_v6 import (
    FEATURES, V6_MODEL, citation_features, fetch_new_topic_2025, parity_check,
)

from src.ml.shap_explanations import explain

router = APIRouter(tags=["Dynamic V6 experimental predictions"])


@lru_cache(maxsize=1)
def validate_v6_parity() -> bool:
    # Cross-check a subset of the real cached V6 2024 citation samples.
    parity_check()
    return True


@lru_cache(maxsize=1)
def load_active_v6():
    if not V6_MODEL.is_file():
        raise FileNotFoundError("Aktif V6 aday model paketi bulunamadi.")
    package = joblib.load(V6_MODEL)  # trusted, project-local file ONLY
    if list(package.get("features") or []) != FEATURES:
        raise ValueError("V6 modelinin 11 ozelligi veya sirasi uyusmuyor.")
    for expert in ("declining", "other"):
        if expert not in package["models"]:
            raise ValueError("V6 model paketinde uzman eksik.")
    return package


@router.get("/research/predict-topic-v6")
def predict_new_openalex_topic_v6(
    topic_id: str = Query(..., min_length=2, max_length=24),
):
    """Never score keyword/title queries; caller must provide a real Topic T-ID.

    Registered topics intentionally use /predictions/v6/{topic_id} instead.
    OpenAlex history is subject to subsequent index revisions.
    """
    tid = topic_id.strip().upper()
    if not re.fullmatch(r"T[0-9]+", tid):
        raise HTTPException(status_code=400, detail="Sadece OpenAlex Topic kimligi (T12345) kabul edilir.")

    try:
        validate_v6_parity()
        package = load_active_v6()
        with requests.Session() as session:
            topic, info = fetch_new_topic_2025(session, tid)
    except ValueError as exc:
        message = str(exc)
        if "1500 kayitli" in message:
            raise HTTPException(
                status_code=409,
                detail="Konu kayitli 1500 konu arasinda. /predictions/v6/{topic_id} kullanin.",
            ) from exc
        raise HTTPException(status_code=422, detail=message) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(
            status_code=404 if code == 404 else 503 if code in (401, 403, 429) else 502,
            detail="OpenAlex Topic bulunamadi veya OpenAlex servisine erisilemedi.",
        ) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="OpenAlex ag istegi basarisiz.") from exc
    except (OSError, RuntimeError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=503, detail=f"Dinamik V6 servisi hazir degil: {exc}") from exc

    features = info["features"]
    missing = [
        name for name in FEATURES
        if pd.isna(features.get(name)) or not math.isfinite(float(features[name]))
    ]
    base = {
        "topic_id": tid,
        "topic_name": topic.get("display_name"),
        "match_type": "openalex_topic",
        "source": "openalex_primary_topic",
        "feature_year": 2025,
        "target_year": 2026,
        "training_period": "2020-2024",
        "model": "V6 two routed random forest experts (experimental)",
        "score_calibrated": False,
        "publication_count_2024": int(info["counts"][2024]),
        "publication_count_2025": int(info["counts"][2025]),
        "citation_sample_size": int(features.get("citation_sample_size") or 0),
        "missing_features": missing,
        "prediction": None,
        "score": None,
        "expert": None,
        "threshold": float(package["threshold"]),
        "note": "Deneysel skor gercek olasilik degildir; OpenAlex gecmis verileri sonradan revize edilebilir.",
    }
    if missing:
        return {**base, "status": "insufficient_features"}
    if float(features["citation_sample_size"]) < 20:
        return {
            **base,
            "status": "insufficient_citation_sample",
            "note": "2024 atif ornegi 20 makaleden az. Bu ihtiyatli politika siniridir.",
        }

    expert = "declining" if float(features["growth_3y_pct"]) < 0 else "other"
    classifier = package["models"][expert]
    classes = list(classifier.classes_)
    if 1 not in classes:
        raise HTTPException(status_code=503, detail="V6 uzmaninin pozitif sinifi bulunamadi.")

    frame = pd.DataFrame([{name: features[name] for name in FEATURES}], columns=FEATURES)
    score = float(classifier.predict_proba(frame)[0, classes.index(1)])
    if not math.isfinite(score) or not (0.0 <= score <= 1.0):
        raise HTTPException(status_code=503, detail="V6 model skoru gecersiz.")

    return {
        **base,
        "status": "experimental_prediction",
        "expert": expert,
        "prediction": int(score >= base["threshold"]),
        "score": round(score, 6),
        "explanation": explain(classifier, frame, score, expert),
    }
