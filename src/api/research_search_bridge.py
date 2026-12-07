"""Taxonomy and model-compatible alternatives for title-only research searches.

OpenAlex Field/Subfield are NOT fed to a Topic or Keyword classifier. Instead,
show individual constituent Topics with existing V6 experimental scores.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import math
import re
import unicodedata

import pandas as pd
import psycopg

from src.api.repository import fetch_all
import requests
from fastapi import APIRouter, HTTPException, Query

from src.ingestion.dynamic_topic_research import api_get

ROOT = Path(__file__).resolve().parents[2]
V6_CSV = ROOT / "data/processed/v6_experts_2026_with2024_candidate.csv"
router = APIRouter(tags=["Research query taxonomy bridge"])
KIND_NAMES = {"field": "Alan (Field)", "subfield": "Alt alan (Subfield)", "topic": "Topic", "keyword": "Keyword"}


def _norm(value):
    t = unicodedata.normalize("NFKC", str(value or "")).casefold().replace("ı", "i")
    return " ".join(re.findall(r"\w+", t, re.UNICODE))


def _entity_id(kind, raw):
    x = str(raw or "").strip().rstrip("/").split("/")[-1]
    if kind in ("field", "subfield"):
        return x if re.fullmatch(r"\d{1,6}", x) else ""
    if kind == "topic":
        return x.upper() if re.fullmatch(r"T\d+", x, re.I) else ""
    return x if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", x) else ""


def _match_score(name, query):
    n, q = _norm(name), _norm(query)
    if not n or not q:
        return None
    if n == q:
        return 0
    if n.startswith(q + " ") or n.startswith(q + ","):
        return 1
    if re.search(r"(?<!\w)" + re.escape(q) + r"(?!\w)", n):
        return 2
    # All query tokens must occur as full tokens, to avoid unrelated suggestions.
    if len(q.split()) > 1 and all(word in n.split() for word in q.split()):
        return 3
    return None


def _api(session, path, params=None):
    try:
        return api_get(session, path, params or {})
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(
            status_code=503 if code in (401, 403, 429) else 502,
            detail="OpenAlex yanıt vermedi veya API kotası doldu.",
        ) from exc
    except (requests.RequestException, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail="OpenAlex bağlantısı kurulamadı.") from exc


def _items(session, kind, query):
    if kind == "field":
        # OpenAlex has only 26 fields, one listing request includes them all.
        response = _api(session, "/fields", {"per_page": 100})
    else:
        response = _api(session, "/" + kind + "s", {"search": query, "per_page": 25})
    results = response.get("results") or []
    if not isinstance(results, list):
        raise HTTPException(status_code=502, detail="OpenAlex varlık listesi hatalı.")
    found = []
    for item in results:
        if not isinstance(item, dict):
            continue
        name = str(item.get("display_name") or "")
        score = _match_score(name, query)
        entity_id = _entity_id(kind, item.get("id"))
        if score is not None and entity_id:
            found.append({
                "kind": kind, "id": entity_id, "name": name,
                "match_rank": score,
            })
    return sorted(found, key=lambda x: (x["match_rank"], len(x["name"])))[:6]


@router.get("/research/bridge/options")
def bridge_options(query: str = Query(..., min_length=2, max_length=150)):
    query = query.strip()
    if len(query) < 2:
        raise HTTPException(400, detail="Arama ifadesi çok kısa.")
    with requests.Session() as session:
        # Field/Subfield before Topic/Keyword for broad exact area names.
        options = []
        for kind in ("subfield", "field", "topic", "keyword"):
            options.extend(_items(session, kind, query))
    kind_order = {"subfield": 0, "field": 1, "topic": 2, "keyword": 3}
    options.sort(key=lambda x: (x["match_rank"], kind_order[x["kind"]], len(x["name"])))
    return {"query": query, "options": options[:18], "autoselected": False,
            "note": "Benzer adlar aynı araştırma konusu değildir; seçimi kullanıcı yapmalıdır."}


def _v6_scores():

    try:
        rows = fetch_all("""
            SELECT
                topic_id,
                status,
                score,
                expert
            FROM public.topic_predictions_v6
            WHERE year = 2025
              AND prediction_year = 2026
            ORDER BY topic_id
        """)

    except psycopg.Error as exc:
        raise HTTPException(
            status_code=503,
            detail="V6 tahminleri veritabanindan alinamadi."
        ) from exc

    if not rows:
        raise HTTPException(
            status_code=503,
            detail="V6 tahmin tablosu bos."
        )

    df = pd.DataFrame(rows)
    required = {"topic_id", "status", "score"}
    if not required.issubset(df.columns):
        raise HTTPException(status_code=503, detail="V6 tahmin CSV sütunları eksik.")
    df = df.loc[df["status"].eq("experimental_prediction")].copy()
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.loc[df["score"].between(0, 1)].drop_duplicates("topic_id")
    return {str(r["topic_id"]): r for r in df.to_dict("records")}


def _yearly_counts(session, kind, entity_id):
    column = "primary_topic.field.id" if kind == "field" else "primary_topic.subfield.id"
    response = _api(session, "/works", {
        "filter": f"publication_year:2016-2025,type:article|preprint,{column}:{entity_id}",
        "group_by": "publication_year", "per_page": 100,
    })
    counts = {year: 0 for year in range(2016, 2026)}
    for item in response.get("group_by") or []:
        year, count = int(item["key"]), int(item["count"])
        if year in counts:
            counts[year] = count
    if sum(counts.values()) != int((response.get("meta") or {}).get("count", -1)):
        raise HTTPException(status_code=502, detail="OpenAlex yıllık yayın toplamı tutarsız.")
    return counts


def _field_topics(session, kind, entity_id):
    # Topic *identities* correspond to the same unit as the existing V6 model.
    # Cursor pagination and bounded requests; report if coverage is incomplete.
    key = "field.id" if kind == "field" else "subfield.id"
    cursor = "*"
    seen = {}
    finished = False
    for _ in range(12):
        response = _api(session, "/topics", {
            "filter": f"{key}:{entity_id}", "per_page": 200,
            "cursor": cursor,
        })
        results = response.get("results") or []
        if not isinstance(results, list):
            raise HTTPException(502, detail="OpenAlex Topic listesi hatalı.")
        for item in results:
            tid = _entity_id("topic", item.get("id"))
            if tid:
                seen[tid] = str(item.get("display_name") or tid)
        new_cursor = (response.get("meta") or {}).get("next_cursor")
        if not results or not new_cursor or new_cursor == cursor:
            finished = True
            break
        cursor = new_cursor
    return seen, finished


@router.get("/research/bridge/area")
def bridge_area(
    kind: str = Query(..., pattern="^(field|subfield)$"),
    entity_id: str = Query(..., min_length=1, max_length=6),
):
    if not re.fullmatch(r"\d{1,6}", entity_id):
        raise HTTPException(400, detail="Geçersiz alan kimliği.")
    with requests.Session() as session:
        response = _api(session, "/" + kind + "s/" + entity_id)
        if not isinstance(response, dict) or not response.get("display_name"):
            raise HTTPException(404, detail="OpenAlex alanı bulunamadı.")
        # Verify OpenAlex returned the requested identity before proceeding.
        if _entity_id(kind, response.get("id")) != entity_id:
            raise HTTPException(502, detail="OpenAlex alan kimliği uyuşmuyor.")
        counts = _yearly_counts(session, kind, entity_id)
        topics, complete = _field_topics(session, kind, entity_id)
    saved = _v6_scores()
    ranked = []
    for topic_id, name in topics.items():
        row = saved.get(topic_id)
        if row is None:
            continue
        score = float(row["score"])
        if not math.isfinite(score):
            continue
        ranked.append({
            "topic_id": topic_id, "topic_name": name,
            "v6_score": round(score, 5),
            "expert": row.get("expert") or "unknown",
        })
    ranked.sort(key=lambda x: x["v6_score"], reverse=True)
    old, new = counts[2024], counts[2025]
    return {
        "kind": kind, "entity_id": entity_id,
        "name": response["display_name"],
        "yearly_data": [{"year": y, "publication_count": counts[y]} for y in counts],
        "total_publications": sum(counts.values()),
        "growth_2025_pct": round((new - old) / old * 100, 2) if old > 0 else None,
        "known_topics_in_area": len(topics), "topics_scan_complete": complete,
        "v6_saved_topic_count": len(ranked),
        "top_topic_predictions": ranked[:20],
        "note": (
            "Yayınlar OpenAlex primary_topic alanına göre sayıldı. V6 skorları "
            "yalnızca ayrı ayrı Topic'lere aittir. Alan için tek bir ML skoru "
            "hesaplanmadı; skorlar olasılık değildir."
        ),
    }
