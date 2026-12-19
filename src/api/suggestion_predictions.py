"""Saved 2026 predictions for suggested Topics (V6) and Keywords (V8).

Read-only. Looks up scores that are already stored in PostgreSQL; it does not
train, re-score or call OpenAlex. V6 (Topic, primary_topic unit) and V8
(Keyword, keyword peak target) are reported separately and never combined.
Scores are uncalibrated ranking scores, not probabilities.
"""
from __future__ import annotations

import logging
import math

from src.api.repository import fetch_all

log = logging.getLogger(__name__)

FEATURE_YEAR = 2025
TARGET_YEAR = 2026

V6_QUERY = """
    WITH ranked AS (
        SELECT
            topic_id,
            score,
            prediction,
            expert,
            RANK() OVER (ORDER BY score DESC) AS rank,
            COUNT(*) OVER () AS pool
        FROM public.topic_predictions_v6
        WHERE year = %(feature_year)s
          AND prediction_year = %(target_year)s
          AND status = 'experimental_prediction'
          AND score IS NOT NULL
          AND score <> 'NaN'::double precision
    )
    SELECT topic_id, score, prediction, expert, rank, pool
    FROM ranked
    WHERE topic_id = ANY(%(ids)s)
"""

V8_QUERY = """
    WITH ranked AS (
        SELECT
            keyword_id,
            model_score,
            RANK() OVER (ORDER BY model_score DESC) AS rank,
            COUNT(*) OVER () AS pool
        FROM public.keyword_predictions_v8
        WHERE year = %(feature_year)s
          AND prediction_year = %(target_year)s
          AND model_score IS NOT NULL
          AND model_score <> 'NaN'::double precision
    )
    SELECT keyword_id, model_score, rank, pool
    FROM ranked
    WHERE keyword_id = ANY(%(ids)s)
"""

NOT_IN_CATALOG = {
    "topic": "Kayıtlı V6 tahmini yok (1500 konuluk katalog dışında). Seçersen canlı V6 hesaplaması denenebilir.",
    "keyword": "Kayıtlı V8 tahmini yok (Keyword kataloğu dışında). Seçersen canlı V8 hesaplaması denenebilir.",
}


# Model-positive items are ~50% (V6) / ~70% (V8) of the 2026 catalogs, so a
# positive decision alone is a weak signal. Items that are also in the top
# decile of their own model's 2026 ranking are marked as strong candidates.
TOP_SHARE = 0.10


def _label(positive: bool, rank: int, pool: int) -> tuple[str, str]:
    if not positive:
        return "lower_signal", "Düşük sinyal"
    if pool and rank <= max(1, math.ceil(pool * TOP_SHARE)):
        return "strong_candidate", "Güçlü yükselen aday"
    return "rising_candidate", "Yükselen aday"


def v8_threshold() -> float | None:
    """Decision threshold stored in the active V8 bundle (read only)."""
    try:
        from src.api.v8_keyword_predictions import MODEL, _load_model

        value = float(_load_model(MODEL.stat().st_mtime_ns)["threshold"])
    except Exception as exc:  # noqa: BLE001 - missing model must not break suggestions
        log.warning("V8 threshold unavailable: %s", exc)
        return None
    return value if math.isfinite(value) else None


def _params(ids: list[str]) -> dict:
    return {"feature_year": FEATURE_YEAR, "target_year": TARGET_YEAR, "ids": ids}


def _v6(ids: list[str]) -> dict[str, dict]:
    out = {}
    for row in fetch_all(V6_QUERY, _params(ids)):
        score = float(row["score"])
        if not (math.isfinite(score) and 0 <= score <= 1):
            continue
        rising = row.get("prediction") is not None and int(row["prediction"]) == 1
        rank, pool = int(row["rank"]), int(row["pool"])
        label, text = _label(rising, rank, pool)
        out[str(row["topic_id"])] = {
            "available": True,
            "model": "V6",
            "score": round(score, 5),
            "rank": rank,
            "pool": pool,
            "label": label,
            "label_text": text,
            "basis": ("V6 kayıtlı 2026 kararı pozitif" if rising else "V6 kayıtlı 2026 kararı negatif")
                     + (" ve V6 sıralamasında ilk %10" if label == "strong_candidate" else ""),
        }
    return out


def _v8(ids: list[str], threshold: float | None) -> dict[str, dict]:
    out = {}
    for row in fetch_all(V8_QUERY, _params(ids)):
        score = float(row["model_score"])
        if not math.isfinite(score):
            continue
        item = {
            "available": True,
            "model": "V8",
            "score": round(score, 5),
            "rank": int(row["rank"]),
            "pool": int(row["pool"]),
            "threshold": threshold,
        }
        if threshold is None:
            item.update(label="unlabeled", label_text="Eşik okunamadı",
                        basis="V8 eşiği okunamadı; yalnızca sıra gösteriliyor")
        else:
            above = score >= threshold
            label, text = _label(above, item["rank"], item["pool"])
            item.update(
                label=label, label_text=text,
                basis=("V8 skoru model eşiğinin üstünde" if above else "V8 skoru model eşiğinin altında")
                      + (" ve V8 sıralamasında ilk %10" if label == "strong_candidate" else ""),
            )
        out[str(row["keyword_id"])] = item
    return out


def attach_predictions(groups: list[dict]) -> dict:
    """Adds a `prediction` dict to every option in place; returns a summary.

    Database errors leave the suggestions usable and are reported in the
    summary instead of failing the whole request.
    """
    options = [o for g in groups for o in g.get("options") or []]
    topic_ids = sorted({o["id"] for o in options if o["kind"] == "topic"})
    keyword_ids = sorted({o["id"] for o in options if o["kind"] == "keyword"})
    summary = {"available": True, "rising_topics": [], "rising_keywords": [], "note": None}
    try:
        v6 = _v6(topic_ids) if topic_ids else {}
        v8 = _v8(keyword_ids, v8_threshold()) if keyword_ids else {}
    except Exception as exc:  # noqa: BLE001 - DB down must not hide suggestions
        log.warning("Saved predictions unavailable: %s", exc)
        for o in options:
            o["prediction"] = {"available": False, "reason": "Kayıtlı tahminler veritabanından okunamadı."}
        summary.update(available=False, note="Kayıtlı V6/V8 tahminleri veritabanından okunamadı.")
        return summary

    for o in options:
        saved = (v6 if o["kind"] == "topic" else v8).get(o["id"])
        o["prediction"] = dict(saved) if saved else {"available": False, "reason": NOT_IN_CATALOG[o["kind"]]}
        if saved and saved["label"] in ("strong_candidate", "rising_candidate"):
            bucket = "rising_topics" if o["kind"] == "topic" else "rising_keywords"
            if all(x["id"] != o["id"] for x in summary[bucket]):
                summary[bucket].append({"id": o["id"], "name": o["name"], "label": saved["label"],
                                        "rank": saved["rank"], "pool": saved["pool"]})
    for key in ("rising_topics", "rising_keywords"):
        summary[key].sort(key=lambda x: x["rank"])
    summary["note"] = (
        "Etiketler yalnızca kayıtlı 2026 model çıktılarına dayanır: Topic'ler V6, Keyword'ler V8. "
        "'Yükselen aday' modelin pozitif kararıdır; 'Güçlü' ayrıca kendi modelinin 2026 sıralamasında ilk %10'dadır. "
        "Skorlar kalibre edilmemiş sıralama skorudur, olasılık değildir; iki model farklı hedefleri "
        "tahmin ettiği için birleştirilmez. Sorgunun kendisi için tek bir tahmin üretilmez."
    )
    return summary


# Share of related keywords that must agree before a direction is stated.
VERDICT_AGREEMENT = 2 / 3


def keyword_verdict(groups: list[dict]) -> dict:
    """One plain-language signal for a long query, from its related Keywords.

    Uses only saved V8 2026 outputs of the Keywords suggested from matching
    works (name-similarity Keywords as fallback). Majority rule on the model's
    own decisions; not a prediction for the query itself and not a probability.
    """
    def keyword_options(source: str | None) -> list[dict]:
        return [o for g in groups if source is None or g.get("source") == source
                for o in g.get("options") or [] if o.get("kind") == "keyword"]

    options = keyword_options("works_aggregation") or keyword_options(None)
    scored = [o for o in options if (o.get("prediction") or {}).get("available")
              and o["prediction"].get("label") in ("strong_candidate", "rising_candidate", "lower_signal")]
    if not scored:
        return {"available": False, "verdict": "unavailable",
                "text": "Değerlendirilemedi",
                "detail": "İlgili anahtar kelimelerin hiçbiri için kayıtlı V8 2026 tahmini yok."}

    positive = [o for o in scored if o["prediction"]["label"] != "lower_signal"]
    share = len(positive) / len(scored)
    mean_pct = sum(o["prediction"]["rank"] / o["prediction"]["pool"] for o in scored) / len(scored)
    if share >= VERDICT_AGREEMENT:
        verdict, text = "rising", "Yükselen"
    elif share <= 1 - VERDICT_AGREEMENT:
        verdict, text = "weak", "Yükseliş sinyali zayıf"
    else:
        verdict, text = "mixed", "Belirsiz"
    return {
        "available": True,
        "verdict": verdict,
        "text": text,
        "positive": len(positive),
        "evaluated": len(scored),
        "mean_rank_percentile": round(100 * mean_pct, 1),
        "keywords": [{"id": o["id"], "name": o["name"],
                      "label": o["prediction"]["label"],
                      "rank": o["prediction"]["rank"], "pool": o["prediction"]["pool"]}
                     for o in scored],
        "detail": f"İlgili anahtar kelimelerde {len(positive)}/{len(scored)} yükselen aday",
    }
