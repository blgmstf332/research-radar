"""Read-only 2026 V7 Keyword predictions from validated PostgreSQL output."""

from __future__ import annotations

import re

import pandas as pd
import psycopg

from fastapi import APIRouter, HTTPException, Query

from src.api.repository import fetch_all


router = APIRouter(
    tags=["V7 experimental keyword predictions"]
)

KEYWORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")


def load_predictions() -> pd.DataFrame:

    try:
        rows = fetch_all("""
            SELECT
                keyword_id,
                keyword_name,
                sampling_band,
                feature_year,
                prediction_year,
                publication_count_2024,
                publication_count_2025,
                growth_2025_pct,
                citation_sample_size,
                citation_velocity_1y,
                citation_velocity_median,
                early_citation_mean,
                model_score,
                strong_candidate_050,
                watch_candidate_0375,
                score_type,
                model_version
            FROM public.keyword_predictions_v7
            WHERE prediction_year = 2026
            ORDER BY keyword_id
        """)

        if not rows:
            raise ValueError("Empty prediction table")

        df = pd.DataFrame(rows)

        df["keyword_id"] = df["keyword_id"].astype(str)

        df["strong_candidate_050"] = (
            df["strong_candidate_050"].astype(int)
        )

        df["watch_candidate_0375"] = (
            df["watch_candidate_0375"].astype(int)
        )

        expected = {
            "keyword_id",
            "keyword_name",
            "sampling_band",
            "feature_year",
            "prediction_year",
            "publication_count_2024",
            "publication_count_2025",
            "growth_2025_pct",
            "citation_sample_size",
            "citation_velocity_1y",
            "citation_velocity_median",
            "early_citation_mean",
            "model_score",
            "strong_candidate_050",
            "watch_candidate_0375",
            "score_type",
            "model_version"
        }

        if (
            not expected.issubset(df.columns)
            or df["keyword_id"].duplicated().any()
        ):
            raise ValueError("Schema or duplicates")

        if (
            not df["feature_year"].eq(2025).all()
            or not df["prediction_year"].eq(2026).all()
        ):
            raise ValueError("Incompatible years")

        if (
            df["model_score"].lt(0)
            | df["model_score"].gt(1)
            | df["model_score"].isna()
        ).any():
            raise ValueError("Invalid scores")

        return df

    except (
        psycopg.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as exc:

        raise HTTPException(
            status_code=503,
            detail="V7 skor tablosu gecersiz."
        ) from exc


def row_to_payload(row: pd.Series) -> dict:

    score = float(row["model_score"])

    return {
        "keyword_id": str(row["keyword_id"]),
        "keyword_name": str(row["keyword_name"]),
        "feature_year": 2025,
        "prediction_year": 2026,
        "model": str(row["model_version"]),
        "model_score": round(score, 6),

        "score_interpretation": (
            "Uncalibrated ranking score; NOT probability or certainty"
        ),

        "candidate_status": (
            "strong_candidate"
            if score >= .5
            else "watch_candidate"
            if score >= .375
            else "lower_signal"
        ),

        "observed_trend": {
            "publication_count_2024": int(
                row["publication_count_2024"]
            ),
            "publication_count_2025": int(
                row["publication_count_2025"]
            ),
            "growth_2025_pct": float(
                row["growth_2025_pct"]
            ),
        },

        "citation_sample": {
            "works": int(
                row["citation_sample_size"]
            ),
            "velocity_2025_mean": float(
                row["citation_velocity_1y"]
            ),
            "velocity_2025_median": float(
                row["citation_velocity_median"]
            ),
            "early_citation_mean": float(
                row["early_citation_mean"]
            ),
            "cohort_publication_year": 2024,
            "citation_cutoff_year": 2025,
        },

        "warning": (
            "Deneysel 2026 tahmini; 401 hedefli Keyword veri setinin uygun "
            "alt kumesinde calisir. 2026 gercek sonuc degildir."
        ),
    }


@router.get("/predictions/v7/keywords")
def v7_top_keywords(
    limit: int = Query(50, ge=1, le=400)
):

    all_rows = load_predictions()

    df = all_rows.sort_values(
        "model_score",
        ascending=False
    ).head(limit)

    return {
        "prediction_year": 2026,
        "total_available": len(all_rows),
        "predictions": [
            row_to_payload(r)
            for _, r in df.iterrows()
        ]
    }


@router.get("/predictions/v7/keywords/{keyword_id}")
def v7_keyword_prediction(keyword_id: str):

    slug = keyword_id.strip().lower()

    if not KEYWORD_RE.fullmatch(slug):
        raise HTTPException(
            status_code=400,
            detail="Gecersiz OpenAlex Keyword ID."
        )

    df = load_predictions()

    matching = df.loc[
        df["keyword_id"] == slug
    ]

    if matching.empty:

        # Outside the 335 precomputed Keyword scores:
        # historical on-demand inference.

        import requests

        from src.ingestion.v7_dynamic_keyword import (
            predict_dynamic_keyword
        )

        try:
            return predict_dynamic_keyword(slug)

        except requests.HTTPError as exc:

            status = (
                exc.response.status_code
                if exc.response is not None
                else None
            )

            if status in (401, 403, 429):
                raise HTTPException(
                    status_code=503,
                    detail="OpenAlex API anahtar veya kota sorunu."
                ) from exc

            raise HTTPException(
                status_code=502,
                detail="OpenAlex sorgusu basarisiz."
            ) from exc

        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502,
                detail="OpenAlex baglanti hatasi."
            ) from exc

        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError
        ) as exc:

            raise HTTPException(
                status_code=503,
                detail=f"V7 dinamik tahmin olusturulamadi: {exc}"
            ) from exc

    from src.ml.shap_explanations import explain_saved_v7

    row = matching.iloc[0]

    return {
        **row_to_payload(row),
        "explanation": explain_saved_v7(row)
    }