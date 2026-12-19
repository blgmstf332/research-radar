"""Separate V8 routes. Existing V7 and V6 routes remain unchanged."""

from __future__ import annotations

from functools import lru_cache

import re
import math
import json
import time
import logging
import threading

import joblib
import pandas as pd
import requests
import psycopg

from fastapi import APIRouter, HTTPException, Query

from src.api.repository import fetch_all

from src.ml.researchradar_v8 import (
    ROOT,
    MODEL,
    RULE,
    dynamic_frame,
    scores,
    explanation
)

from src.ingestion.resolve_research_query import (
    Resolution,
    fetch_counts
)

from src.ingestion.keyword_citations_collect_v7 import (
    load_or_fetch,
    citation_metrics
)


router = APIRouter(
    tags=["V8 final keyword breakout"]
)

SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")

LOCK = threading.RLock()

LOG = logging.getLogger(__name__)


def activation_allowed(meta):

    if meta.get("gate_passed") is True:
        return True

    checks = meta.get("checks", {})
    override = meta.get("manual_activation", {})

    return (
        meta.get("gate_passed") is False
        and meta.get("winner") == "extra_trees"
        and len(checks) == 9
        and sum(v is True for v in checks.values()) == 8
        and checks.get("2024_seen_catalog_ap") is False
        and override.get("approved") is True
        and override.get("failed_criterion")
        == "2024_seen_catalog_ap"
    )


@lru_cache(maxsize=2)
def _load_model(ms):

    return joblib.load(MODEL)


def active():

    b = _load_model(
        MODEL.stat().st_mtime_ns
    )

    rows = fetch_all("""
        SELECT
            keyword_id,
            keyword_name,
            sampling_band,
            year,
            publication_count,
            log_publication_count,
            growth_1y_pct,
            growth_2y_pct,
            growth_3y_pct,
            growth_acceleration,
            growth_stability,
            publication_count_cite,
            citation_sample_size,
            citation_velocity_1y,
            citation_velocity_median,
            early_citation_mean,
            prior_peak,
            required_next_count,
            previous_count,
            peak_gap_pct,
            trend_log_slope,
            trend_log_residual,
            trend_positive_fraction,
            recent_vs_prior_pct,
            citation_mean_median_gap,
            citation_coverage,
            early_to_next_citation_ratio,
            model_score
        FROM public.keyword_predictions_v8
        WHERE prediction_year = 2026
        ORDER BY keyword_id
    """)

    if not rows:
        raise ValueError("Empty V8 prediction table")

    d = pd.DataFrame(rows)

    d["keyword_id"] = d["keyword_id"].astype(str)

    if (
        not activation_allowed(b["metadata"])
        or b["feature_year"] != 2025
        or b["prediction_year"] != 2026
        or d.keyword_id.duplicated().any()
        or not d.year.eq(2025).all()
    ):
        raise ValueError("V8 activation invalid")

    p = scores(
        b["model"],
        b["features"],
        d
    )

    if not (
        abs(p - d.model_score.to_numpy()) <= 1e-6
    ).all():
        raise ValueError("Saved V8 scores inconsistent")

    return b, d


def payload(b, row, explain=False, dynamic=False):

    r = row.iloc[0]

    score = float(r.model_score)
    threshold = float(b["threshold"])
    m = b["metadata"]

    result = dict(
        keyword_id=str(r.keyword_id),
        keyword_name=str(r.keyword_name),
        feature_year=2025,
        prediction_year=2026,
        model="v8_keyword_final",
        model_score=score,
        threshold=threshold,

        uses_citations=any(
            c in b["features"]
            for c in [
                "citation_velocity_1y",
                "citation_velocity_median",
                "early_citation_mean"
            ]
        ),

        prediction_available=True,

        inference_source=(
            "on_demand_keyword"
            if dynamic
            else "catalog"
        ),

        candidate_status=(
            "strong_candidate"
            if score >= threshold
            else "lower_signal"
        ),

        score_interpretation=(
            "Uncalibrated ranking score; not probability"
        ),

        target=RULE,

        prior_peak=int(r.prior_peak),

        required_next_count=int(
            r.required_next_count
        ),

        observed_trend=dict(
            publication_count_2024=int(
                r.previous_count
            ),
            publication_count_2025=int(
                r.publication_count
            ),
            growth_2025_pct=float(
                r.growth_1y_pct
            )
        ),

        citation_sample=dict(
            works=int(
                r.citation_sample_size
            ),
            velocity_2025_mean=float(
                r.citation_velocity_1y
            ),
            velocity_2025_median=float(
                r.citation_velocity_median
            ),
            early_citation_mean=float(
                r.early_citation_mean
            )
        ),

        validation={
            "method": m["winner"],

            "seen": m["retrospective"][
                "2024_seen_catalog"
            ][m["winner"]],

            "heldout": m["retrospective"][
                "2024_heldout_keyword"
            ][m["winner"]]
        },

        warning=(
            "2024 geriye dönük test; seçilmiş katalog; "
            "skor olasılık değildir. "
            "2026 gerçekleşmeleri ve bilimsel yenilik doğrulanmadı."
        )
    )

    result["automatic_gate_passed"] = m["gate_passed"]

    result["manual_activation"] = m.get(
        "manual_activation"
    )

    if m.get("manual_activation"):
        result["warning"] += (
            " " + m["manual_activation"]["note"]
        )

    if explain:

        try:
            result["explanation"] = explanation(
                b,
                row
            )

        except Exception:

            LOG.exception("V8 explanation failed")

            result["explanation"] = {
                "status": "unavailable",
                "reason": (
                    "V8 açıklaması hesaplanamadı; "
                    "skor değiştirilmedi."
                )
            }

    return result


@router.get("/predictions/v8/keywords")
def top(
    limit: int = Query(50, ge=1, le=400)
):

    try:

        b, d = active()

        return {
            "prediction_year": 2026,
            "total_available": len(d),

            "predictions": [
                payload(b, d.loc[[i]])

                for i in d.sort_values(
                    "model_score",
                    ascending=False
                ).head(limit).index
            ]
        }

    except (
        psycopg.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError
    ) as exc:

        raise HTTPException(
            503,
            "V8 model/veri kaynakları doğrulanamadı."
        ) from exc


@router.get("/predictions/v8/keywords/{keyword_id}")
def keyword(keyword_id: str):

    slug = keyword_id.lower().strip()

    if len(slug) > 140 or not SLUG.fullmatch(slug):
        raise HTTPException(
            400,
            "Geçersiz keyword ID"
        )

    try:

        b, d = active()

        r = d[d.keyword_id == slug]

        if len(r):
            return payload(b, r, True)

        # Reuse the existing V7 citation cache / historical API method,
        # new result cache.

        cache = (
            ROOT
            / "data/processed/v8_final/dynamic"
            / f"{slug}.json"
        )

        stamp = MODEL.stat().st_mtime_ns

        with LOCK:

            if (
                cache.exists()
                and time.time() - cache.stat().st_mtime
                < 7 * 86400
            ):

                try:

                    saved = json.loads(
                        cache.read_text(encoding="utf-8")
                    )

                    if saved["stamp"] == stamp:
                        return saved["result"]

                except (ValueError, KeyError, OSError):
                    pass

            with requests.Session() as session:

                counts = fetch_counts(
                    session,
                    Resolution(
                        query=slug,
                        matched_name=slug.replace("-", " "),
                        mode="openalex_keyword",
                        entity_id=slug,
                        candidates=[]
                    )
                )

                if (
                    counts[2025] < 20
                    or min(
                        counts[y]
                        for y in [2022, 2023, 2024]
                    ) <= 0
                ):

                    return {
                        "prediction_available": False,
                        "reason": (
                            "2025 veya geçmiş yayın verileri yetersiz."
                        )
                    }

                works = load_or_fetch(
                    session,
                    slug,
                    2024,
                    counts[2024],
                    {
                        "api": 0,
                        "cache": 0,
                        "zero_cohorts": 0
                    }
                )

                cite = citation_metrics(
                    works,
                    2024
                )

            if cite["citation_sample_size"] < 1:

                return {
                    "prediction_available": False,
                    "reason": "Geçerli atıf örneklemi yok."
                }

            r = dynamic_frame(
                counts,
                cite,
                slug
            )

            r["keyword_name"] = slug.replace("-", " ")

            r["model_score"] = scores(
                b["model"],
                b["features"],
                r
            )

            result = payload(
                b,
                r,
                True,
                True
            )

            cache.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            tmp = cache.with_suffix(".tmp")

            tmp.write_text(
                json.dumps(
                    {
                        "stamp": stamp,
                        "result": result
                    },
                    ensure_ascii=False,
                    allow_nan=False
                ),
                encoding="utf-8"
            )

            tmp.replace(cache)

            return result

    except requests.RequestException as exc:

        raise HTTPException(
            502,
            "OpenAlex isteği başarısız."
        ) from exc

    except (
        psycopg.Error,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError
    ) as exc:

        LOG.exception("V8 request failed")

        raise HTTPException(
            503,
            "V8 tahmini üretilemedi; eski model sonucu V8 gibi gösterilmedi."
        ) from exc