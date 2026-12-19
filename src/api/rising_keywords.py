"""Top-N rising keyword candidates from saved V8 Keyword predictions.

Read-only. Reuses the V8 module's own loader (PostgreSQL rows + saved-score
consistency check against the active model) and payload builder, so scores,
threshold and candidate status are identical to /predictions/v8/keywords.
V8 answers a different question than V6 (keyword "meaningful new peak"), so
these lists are shown separately and never merged with V6 topic scores.
"""

from __future__ import annotations

import psycopg
from fastapi import APIRouter, HTTPException, Query

from src.api import v8_keyword_predictions as v8


router = APIRouter(tags=["V8 rising keyword rankings"])


# OpenAlex keywords carry no field/domain, so Computer Science keywords are
# a manual, name-based selection from the 335-keyword V8 catalog. Kept
# conservative: only keywords that clearly belong to computing.
CS_KEYWORD_IDS = frozenset({
    "generative-ai",
    "artificial-intelligence-adoption",
    "prompt-engineering",
    "machine-learning",
    "gaussian-process-regression",
    "intelligent-transportation-systems",
    "real-time-data-acquisition",
    "spectral-clustering",
    "mobile-robots",
    "voip",
    "authenticated-key-exchange",
})

SCOPES = {
    "computer-science": {
        "label": "Computer Science",
        "definition": (
            "OpenAlex keyword'lerinin resmi alan bilgisi yoktur; V8 "
            "katalogundaki 335 keyword icinden bilgisayar bilimine acikca "
            "ait olanlar isimlerine gore elle secildi "
            f"({len(CS_KEYWORD_IDS)} keyword)."
        ),
    },
    "global": {
        "label": "Tum alanlar",
        "definition": "V8 katalogundaki tum keyword'ler; filtre yok.",
    },
}


@router.get("/rankings/v8/rising-keywords")
def get_rising_keywords(
    scope: str = Query("global", description="computer-science | global"),
    limit: int = Query(10, ge=1, le=50),
):
    """Top-N V8 keywords by saved 2026 model score (ranking, not probability)."""

    key = scope.strip().lower()
    config = SCOPES.get(key)
    if config is None:
        raise HTTPException(
            status_code=400,
            detail="Gecersiz kapsam. 'computer-science' veya 'global' kullanin.",
        )

    try:
        bundle, frame = v8.active()
        if key == "computer-science":
            frame = frame[frame.keyword_id.isin(CS_KEYWORD_IDS)]
        ordered = frame.sort_values(
            ["model_score", "keyword_id"], ascending=[False, True]
        )
        items = [
            {"rank": rank, **v8.payload(bundle, ordered.loc[[index]])}
            for rank, index in enumerate(ordered.head(limit).index, start=1)
        ]
        threshold = float(bundle["threshold"])
    except (psycopg.Error, OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="V8 keyword siralamasi dogrulanamadi.",
        ) from exc

    for item in items:
        item.pop("validation", None)

    return {
        "scope": key,
        "scope_label": config["label"],
        "scope_definition": config["definition"],
        "model": "v8_keyword_final (Extra Trees)",
        "target": v8.RULE,
        "feature_year": 2025,
        "target_year": 2026,
        "threshold": threshold,
        "score_type": "ranking_score",
        "score_calibrated": False,
        "candidate_pool": int(len(frame)),
        "note": (
            "Skorlar yalnizca siralama icindir; kalibre edilmis olasilik "
            "veya kesin 2026 sonucu degildir. V6 konu skorlariyla "
            "karsilastirilmaz."
        ),
        "returned": len(items),
        "items": items,
    }
