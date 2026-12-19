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


LABELS = ("strong_candidate", "rising_candidate", "lower_signal")
MAX_LIVE_KEYWORDS = 3
BASIS_NOTE = {
    "keyword_v8_saved": "Kayıtlı V8 sıralama sinyali; olasılık değildir.",
    "keyword_v8_live": "Mevcut V8 modeliyle canlı hesaplandı; sıralama sinyali, olasılık değildir.",
    "topic_v6_saved": "İlgili Topic'lerin kayıtlı V6 sıralama sinyali; olasılık değildir.",
}
BASIS_HEADER = {
    "keyword_v8_saved": "Anahtar kelimelere göre 2026",
    "keyword_v8_live": "Anahtar kelimelere göre 2026",
    "topic_v6_saved": "İlgili konulara göre 2026",
}


def _majority(items: list[dict], basis: str, unit: str) -> dict:
    """items: [{id, name, label, rank, pool}] from ONE model; majority rule."""
    positive = [x for x in items if x["label"] != "lower_signal"]
    share = len(positive) / len(items)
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
        "basis": basis,
        "header": BASIS_HEADER[basis],
        "note": BASIS_NOTE[basis],
        "positive": len(positive),
        "evaluated": len(items),
        "mean_rank_percentile": round(100 * sum(x["rank"] / x["pool"] for x in items) / len(items), 1),
        "keywords": items,
        "detail": f"İlgili {unit} {len(positive)}/{len(items)} yükselen aday",
    }


def _saved_items(options: list[dict]) -> list[dict]:
    out = []
    for o in options:
        p = o.get("prediction") or {}
        if p.get("available") and p.get("label") in LABELS:
            out.append({"id": o["id"], "name": o["name"], "label": p["label"],
                        "rank": p["rank"], "pool": p["pool"]})
    return out


def keyword_verdict(groups: list[dict]) -> dict:
    """One plain-language signal for a long query.

    Order of evidence, never mixed in one verdict:
    1. saved V8 2026 outputs of the related Keywords;
    2. otherwise saved V6 2026 outputs of the related Topics.
    Related Keywords without a saved V8 output are listed in
    `live_keyword_ids` so the client can ask for a live V8 run with the
    existing model (/research/keyword-verdict/live). Majority rule on the
    model's own decisions; not a probability, not a score for the query.
    """
    def options_of(kind: str) -> list[dict]:
        works = [o for g in groups if g.get("source") == "works_aggregation"
                 for o in g.get("options") or [] if o.get("kind") == kind]
        return works or [o for g in groups for o in g.get("options") or [] if o.get("kind") == kind]

    keywords, topics = options_of("keyword"), options_of("topic")
    live_ids = [o["id"] for o in keywords
                if not (o.get("prediction") or {}).get("available")][:MAX_LIVE_KEYWORDS]

    saved_kw = _saved_items(keywords)
    if saved_kw:
        result = _majority(saved_kw, "keyword_v8_saved", "anahtar kelimelerde")
    else:
        saved_topics = _saved_items(topics)
        if saved_topics:
            result = _majority(saved_topics, "topic_v6_saved", "Topic'lerde")
        else:
            result = {"available": False, "verdict": "unavailable", "text": "Değerlendirilemedi",
                      "basis": None, "header": BASIS_HEADER["keyword_v8_saved"],
                      "note": "Kayıtlı V6/V8 tahmini bulunamadı.",
                      "detail": "İlgili anahtar kelime ve konuların hiçbiri için kayıtlı 2026 tahmini yok."}
    # Live V8 only helps when no saved keyword evidence exists.
    result["live_keyword_ids"] = [] if saved_kw else live_ids
    return result


def catalog_rank(score: float) -> tuple[int, int]:
    """Where a live V8 score would sit in the saved 2026 V8 ranking."""
    rows = fetch_all(
        """
        SELECT COUNT(*) FILTER (WHERE model_score > %(score)s) AS above,
               COUNT(*) AS pool
        FROM public.keyword_predictions_v8
        WHERE year = %(feature_year)s AND prediction_year = %(target_year)s
          AND model_score IS NOT NULL AND model_score <> 'NaN'::double precision
        """,
        {"score": score, "feature_year": FEATURE_YEAR, "target_year": TARGET_YEAR},
    )
    row = rows[0]
    pool = int(row["pool"])
    return min(int(row["above"]) + 1, max(pool, 1)), pool


def live_keyword_verdict(results: list[tuple[str, dict]]) -> dict:
    """Verdict from live V8 outputs: [(keyword_id, v8 payload or failure)]."""
    items, skipped = [], []
    for slug, r in results:
        score, threshold = r.get("model_score"), r.get("threshold")
        if not r.get("prediction_available") or score is None or threshold is None:
            skipped.append({"id": slug, "reason": r.get("reason") or "V8 tahmini üretilemedi."})
            continue
        score, threshold = float(score), float(threshold)
        rank, pool = catalog_rank(score)
        label, _ = _label(score >= threshold, rank, pool)
        items.append({"id": slug, "name": str(r.get("keyword_name") or slug.replace("-", " ")),
                      "label": label, "rank": rank, "pool": pool, "score": round(score, 5)})
    if not items:
        return {"available": False, "verdict": "unavailable", "text": "Değerlendirilemedi",
                "basis": "keyword_v8_live", "header": BASIS_HEADER["keyword_v8_live"],
                "note": BASIS_NOTE["keyword_v8_live"], "skipped": skipped,
                "detail": "İlgili anahtar kelimeler için canlı V8 tahmini üretilemedi (yetersiz yayın/atıf verisi)."}
    result = _majority(items, "keyword_v8_live", "anahtar kelimelerde")
    result["skipped"] = skipped
    return result
