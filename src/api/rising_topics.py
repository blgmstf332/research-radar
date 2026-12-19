"""Top-N rising topic candidates from saved V6 Topic predictions.

Read-only: reads public.topic_predictions_v6 from PostgreSQL. It does not
train, re-score or call OpenAlex. V8 keyword predictions are deliberately not
used here because they answer a different question (keyword peak target).
"""

from __future__ import annotations

import math

import psycopg
from fastapi import APIRouter, HTTPException, Query

from src.api.repository import fetch_all


router = APIRouter(tags=["V6 rising topic rankings"])


FEATURE_YEAR = 2025
TARGET_YEAR = 2026

# "Computer Science" = OpenAlex field "Computer Science" (field id 17,
# domain "Physical Sciences"). Matched on the field column stored with each
# V6 prediction, which equals public.topics.field for all 1500 topics.
SCOPES = {
    "computer-science": {
        "label": "Computer Science",
        "field": "Computer Science",
        "definition": (
            "OpenAlex 'field' degeri 'Computer Science' olan konular "
            "(OpenAlex field 17, domain: Physical Sciences)."
        ),
    },
    "global": {
        "label": "Tum alanlar",
        "field": None,
        "definition": (
            "V6 tahmini bulunan tum konular; alan filtresi uygulanmaz."
        ),
    },
}


RANKING_QUERY = """
    SELECT
        p.topic_id,
        p.topic_name,
        p.domain,
        p.field,
        t.subfield,
        p.score,
        p.expert,
        p.prediction,
        p.growth_3y_pct,
        c_prev.publication_count AS publication_count_prev,
        c_cur.publication_count AS publication_count_feature_year,
        COUNT(*) OVER () AS candidate_pool
    FROM public.topic_predictions_v6 AS p
    LEFT JOIN public.topics AS t
        ON t.topic_id = p.topic_id
    LEFT JOIN public.topic_year_counts AS c_cur
        ON c_cur.topic_id = p.topic_id
       AND c_cur.year = p.year
    LEFT JOIN public.topic_year_counts AS c_prev
        ON c_prev.topic_id = p.topic_id
       AND c_prev.year = p.year - 1
    WHERE p.year = %(feature_year)s
      AND p.prediction_year = %(target_year)s
      AND p.status = 'experimental_prediction'
      AND p.score IS NOT NULL
      AND p.score <> 'NaN'::double precision
      AND (%(field)s::text IS NULL OR p.field = %(field)s::text)
    ORDER BY p.score DESC, p.topic_id
"""


def _number(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _growth_pct(previous, current):
    if previous is None or current is None or previous <= 0:
        return None
    return round((current - previous) / previous * 100, 2)


def rank_rows(rows, limit):
    """Shape DB rows into ranked items; rows must already be ordered."""

    items = []
    for rank, row in enumerate(rows[:limit], start=1):
        previous = row.get("publication_count_prev")
        current = row.get("publication_count_feature_year")
        items.append({
            "rank": rank,
            "topic_id": row["topic_id"],
            "topic_name": row["topic_name"],
            "domain": row.get("domain"),
            "field": row.get("field"),
            "subfield": row.get("subfield"),
            "score": _number(row["score"]),
            "expert": row.get("expert"),
            "prediction": (
                int(row["prediction"])
                if row.get("prediction") is not None
                else None
            ),
            "publication_count_2024": previous,
            "publication_count_2025": current,
            "growth_2025_pct": _growth_pct(previous, current),
            "growth_3y_pct": _number(row.get("growth_3y_pct")),
        })
    return items


@router.get("/rankings/v6/rising-topics")
def get_rising_topics(
    scope: str = Query("global", description="computer-science | global"),
    limit: int = Query(10, ge=1, le=50),
):
    """Top-N V6 topics by saved 2026 model score (ranking, not probability)."""

    config = SCOPES.get(scope.strip().lower())
    if config is None:
        raise HTTPException(
            status_code=400,
            detail="Gecersiz kapsam. 'computer-science' veya 'global' kullanin.",
        )

    try:
        rows = fetch_all(RANKING_QUERY, {
            "feature_year": FEATURE_YEAR,
            "target_year": TARGET_YEAR,
            "field": config["field"],
        })
    except psycopg.Error as exc:
        raise HTTPException(
            status_code=503,
            detail="V6 siralama verileri veritabanindan alinamadi.",
        ) from exc

    items = rank_rows(rows, limit)

    return {
        "scope": scope.strip().lower(),
        "scope_label": config["label"],
        "scope_definition": config["definition"],
        "model": "V6 two routed random forest experts",
        "target": (
            "target_hybrid_rise: gelecek yil buyumesi pozitif ve alan "
            "medyaninin en az 5 yuzde puan uzerinde"
        ),
        "feature_year": FEATURE_YEAR,
        "target_year": TARGET_YEAR,
        "score_type": "ranking_score",
        "score_calibrated": False,
        "candidate_pool": int(rows[0]["candidate_pool"]) if rows else 0,
        "coverage_note": (
            "Siralama, ResearchRadar'in 1500 konuluk OpenAlex Topic "
            "orneklemi icindedir (her domain icin 375 konu); OpenAlex'teki "
            "tum konular degildir."
        ),
        "note": (
            "Skorlar yalnizca siralama icindir; kalibre edilmis yukselis "
            "olasiligi veya kesin 2026 sonucu degildir."
        ),
        "returned": len(items),
        "items": items,
    }
