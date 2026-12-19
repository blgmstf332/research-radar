"""ResearchRadar: OpenAlex classified alternatives for multi-part research queries.

Never infer a single prediction for a query by combining unrelated Topic/Keyword counts.
The user must explicitly choose a classified identity before V6/V7 inference.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import psycopg
import requests
from fastapi import APIRouter, HTTPException, Query
from src.ingestion.dynamic_topic_research import api_get
from src.ingestion.resolve_research_query import LONG_QUERY_MIN_TERMS, key_terms
from src.api.suggestion_predictions import (
    MAX_LIVE_KEYWORDS,
    attach_predictions,
    keyword_verdict,
    live_keyword_verdict,
)

router = APIRouter(tags=["ResearchRadar related topics"])
STOP = {
    "a", "an", "and", "or", "the", "for", "in", "on", "of", "to", "with", "by", "as", "from", "using",
    "ve", "veya", "ile", "icin", "için", "and", "their", "through", "towards", "toward", "based",
}
GENERIC = {"technology", "technologies", "approach", "approaches", "application", "applications",
           "research", "methods", "method", "systems", "system", "study", "studies", "development", "developments"}
SPLIT_RE = re.compile(r"\s+(?:and|ve|with|ile|or|veya|&)\s+|\s*[;,/]\s*", re.IGNORECASE)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or "")).casefold().replace("ı", "i")
    return " ".join(re.findall(r"[\w]+", s, re.UNICODE))


def _tokens(s: str) -> list[str]:
    return [x for x in _norm(s).split() if x not in STOP and len(x) > 1]


def _parts(query: str) -> list[str]:
    portions = [p.strip(" .,-") for p in SPLIT_RE.split(query) if p.strip(" .,-")]
    if not portions:
        return [query]
    # Many scientific descriptions are joined with a conjunction. Treat them as
    # independent components; do not interpret the split as proof of equivalence.
    return portions[:3]


def _variants(part: str) -> list[str]:
    tokens = _tokens(part)
    if not tokens:
        return []
    out = [part]
    short = [t for t in tokens if t not in GENERIC]
    if short and _norm(" ".join(short)) != _norm(part):
        out.append(" ".join(short))
    if len(short) >= 3:
        out.append(" ".join(short[:2]))
    elif len(tokens) >= 3:
        out.append(" ".join(tokens[:2]))
    return list(dict.fromkeys(out))[:3]


def _identity(kind: str, raw: object) -> str:
    value = str(raw or "").strip().rstrip("/").split("/")[-1]
    if kind == "topic":
        return value.upper() if re.fullmatch(r"(?i)T\d+", value) else ""
    return value.lower() if re.fullmatch(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", value) else ""


def _relevance(original: str, name: str) -> tuple[float, int]:
    q = set(_tokens(original))
    n = set(_tokens(name))
    if not q or not n:
        return 0.0, 0
    intersection = q & n
    overlap = len(intersection)
    # Require 2 independent meaningful tokens for compound scientific phrases.
    # A one-word hit in "post-quantum security" should not endorse a generic security topic.
    if len(q) >= 3 and overlap < 2:
        return 0.0, overlap
    if len(q) == 2 and overlap < 1:
        return 0.0, overlap
    if len(q) == 1 and overlap < 1:
        return 0.0, overlap
    coverage = sum(2.0 if x not in GENERIC else 0.65 for x in intersection) / max(
        1.0, sum(2.0 if x not in GENERIC else 0.65 for x in q)
    )
    similarity = 2 * overlap / (len(q) + len(n))
    contiguous = 0.12 if _norm(original) in _norm(name) else 0.0
    score = 0.68 * coverage + 0.32 * similarity + contiguous
    return min(score, 1.0), overlap


def _get(session: requests.Session, path: str, params: dict | None = None) -> dict:
    try:
        data = api_get(session, path, params or {})
    except requests.HTTPError as e:
        status = e.response.status_code if e.response is not None else 502
        raise HTTPException(503 if status in (401, 403, 429) else 502,
                            detail="OpenAlex erişimi veya günlük kota sorunu.") from e
    except (requests.RequestException, RuntimeError, ValueError) as e:
        raise HTTPException(503, detail="OpenAlex araştırma servisine erişilemedi.") from e
    if not isinstance(data, dict):
        raise HTTPException(502, detail="OpenAlex yanıtı geçersiz.")
    return data


WORKS_BASE_FILTER = "publication_year:2016-2025,type:article|preprint"
WORKS_GROUP_LABELS = {
    "topic": "Eşleşen yayınlarda en sık Topic'ler",
    "keyword": "Eşleşen yayınlarda en sık Keyword'ler",
}
MAX_WORKS_OPTIONS = 6


def _term_sets(terms: list[str]) -> list[list[str]]:
    """All key terms first; if nothing matches, one bounded relaxation."""
    sets = [terms]
    relaxed = terms[:max(3, (len(terms) + 1) // 2)]
    if len(relaxed) < len(terms):
        sets.append(relaxed)
    return sets


def _group_options(kind: str, response: dict, total: int, terms: list[str]) -> list[dict]:
    options = []
    for row in response.get("group_by") or []:
        if not isinstance(row, dict):
            continue
        raw_key = str(row.get("key") or "")
        if raw_key.rstrip("/").split("/")[-1].casefold() == "unknown":
            continue
        entity_id = _identity(kind, raw_key)
        name = str(row.get("key_display_name") or "")
        try:
            count = int(row.get("count") or 0)
        except (TypeError, ValueError):
            continue
        if not entity_id or not name or count <= 0:
            continue
        options.append({
            "kind": kind, "id": entity_id, "name": name,
            "source": "works_aggregation",
            "matched_works": count,
            # Share of matching works; descriptive, not a probability.
            "matched_share": round(count / total, 4) if total else None,
            "search_terms": terms,
        })
    options.sort(key=lambda o: (-o["matched_works"], len(o["name"])))
    return options[:MAX_WORKS_OPTIONS]


def _works_aggregation(session: requests.Session, query: str) -> tuple[list[dict], dict | None]:
    """Topics/Keywords of works whose title+abstract contain the query's key terms.

    Topic (V6 unit) and Keyword (V8 unit) groups stay separate; counts of
    different entities are never summed into one series or score.
    """
    terms = key_terms(query)
    if not terms:
        return [], None
    for used in _term_sets(terms):
        flt = WORKS_BASE_FILTER + ",title_and_abstract.search:" + " ".join(used)
        topics = _get(session, "/works", {"filter": flt, "group_by": "primary_topic.id", "per_page": 50})
        total = int((topics.get("meta") or {}).get("count") or 0)
        if total == 0:
            continue
        keywords = _get(session, "/works", {"filter": flt, "group_by": "keywords.id", "per_page": 50})
        groups = [
            {"component": WORKS_GROUP_LABELS["topic"], "source": "works_aggregation",
             "options": _group_options("topic", topics, total, used)},
            {"component": WORKS_GROUP_LABELS["keyword"], "source": "works_aggregation",
             "options": _group_options("keyword", keywords, total, used)},
        ]
        info = {"search_terms": used, "relaxed": used != terms, "matched_works": total}
        return groups, info
    return [], {"search_terms": terms, "relaxed": False, "matched_works": 0}


@router.get("/research/related")
def related(query: str = Query(..., min_length=3, max_length=150)):
    query = query.strip()
    components = _parts(query)
    groups = []
    works_info = None
    with requests.Session() as session:
        for component in components:
            scored: dict[tuple[str, str], dict] = {}
            variants = _variants(component)
            # Up to 4 search requests per component (two variants x two entity types).
            for variant in variants[:2]:
                for kind in ("topic", "keyword"):
                    response = _get(session, "/" + kind + "s", {"search": variant, "per_page": 15})
                    for rec in response.get("results") or []:
                        if not isinstance(rec, dict):
                            continue
                        name = str(rec.get("display_name") or "")
                        entity_id = _identity(kind, rec.get("id"))
                        if not entity_id or not name:
                            continue
                        score, overlap = _relevance(component, name)
                        if score < 0.30:
                            continue
                        key = kind, entity_id
                        new = {"kind": kind, "id": entity_id, "name": name,
                               "matched_component": component, "token_overlap": overlap,
                               "name_similarity": round(score, 3)}
                        if key not in scored or scored[key]["name_similarity"] < new["name_similarity"]:
                            scored[key] = new
            opts = sorted(scored.values(), key=lambda row: (-row["name_similarity"], -row["token_overlap"],
                                                         row["kind"] != "topic", len(row["name"])))[:6]
            groups.append({"component": component, "source": "name_similarity", "options": opts})
        # Long titles rarely share words with short Topic/Keyword names, so the
        # name match above finds little. Ask which Topics/Keywords the matching
        # works are classified under instead.
        no_name_match = not any(g["options"] for g in groups)
        if len(key_terms(query)) >= LONG_QUERY_MIN_TERMS or no_name_match:
            works_groups, works_info = _works_aggregation(session, query)
            groups = works_groups + [g for g in groups if g["options"]]
    predictions = attach_predictions(groups)
    return {"query": query, "components": groups, "works_search": works_info,
            "predictions": predictions,
            "keyword_verdict": keyword_verdict(groups),
            "notice": ("Öneriler, adı sorguya benzeyen Topic/Keyword'lere veya sorgu terimlerini "
                       "başlık/özetinde içeren yayınların OpenAlex sınıflandırmalarına dayanır. "
                       "Aynı bilimsel konu oldukları ya da 2026'da yükselecekleri anlamına gelmez; "
                       "yayın payı bir olasılık değildir.")}


@router.get("/research/related/series")
def related_series(kind: str = Query(..., pattern="^(topic|keyword)$"),
                   entity_id: str = Query(..., min_length=1, max_length=100)):
    clean = _identity(kind, entity_id)
    if not clean or clean != entity_id:
        raise HTTPException(400, detail="Geçersiz OpenAlex kimliği.")
    with requests.Session() as session:
        meta = _get(session, "/" + kind + "s/" + clean)
        if _identity(kind, meta.get("id")) != clean:
            raise HTTPException(502, detail="OpenAlex kimliği uyuşmuyor.")
        title = str(meta.get("display_name") or clean)
        selection = "primary_topic.id" if kind == "topic" else "keywords.id"
        works = _get(session, "/works", {
            "filter": f"publication_year:2016-2025,type:article|preprint,{selection}:{clean}",
            "group_by": "publication_year", "per_page": 100,
        })
    counts = {year: 0 for year in range(2016, 2026)}
    for row in works.get("group_by") or []:
        try:
            year = int(row["key"])
            count = int(row["count"])
        except (KeyError, ValueError, TypeError) as err:
            raise HTTPException(502, detail="OpenAlex yıllık sayım biçimi geçersiz.") from err
        if year in counts:
            counts[year] += count
    total = sum(counts.values())
    expected = (works.get("meta") or {}).get("count")
    if expected is not None and total != int(expected):
        raise HTTPException(502, detail="OpenAlex yıllık sayımları tutarsız.")
    prev, last = counts[2024], counts[2025]
    return {
        "match_type": "openalex_topic" if kind == "topic" else "openalex_keyword",
        "topic_id": clean if kind == "topic" else None,
        "keyword_id": clean if kind == "keyword" else None,
        "topic_name": title, "query": title,
        "yearly_data": [{"year": year, "publication_count": value} for year, value in counts.items()],
        "total_publications": total, "active_years": sum(x > 0 for x in counts.values()),
        "latest_growth_pct": round(100 * (last - prev) / prev, 2) if prev else None,
        "data_status": "ok" if total else "no_publications",
        "source_note": "OpenAlex sınıflandırılmış " + kind + " makaleleri; başlık araması değildir.",
    }


@router.get("/research/keyword-verdict/live")
def keyword_verdict_live(ids: str = Query(..., min_length=1, max_length=500)):
    """Run the EXISTING V8 model on up to 3 related keywords without saved output.

    Delegates to /predictions/v8/keywords/{id} (same features, model, 7-day
    cache); nothing is trained or re-fitted here.
    """
    from src.api.v8_keyword_predictions import keyword as v8_keyword

    slugs = [x.strip().lower() for x in ids.split(",") if x.strip()]
    slugs = list(dict.fromkeys(slugs))[:MAX_LIVE_KEYWORDS]
    if not slugs or any(_identity("keyword", s) != s for s in slugs):
        raise HTTPException(400, detail="Geçersiz keyword kimliği.")
    results = []
    for slug in slugs:
        try:
            results.append((slug, v8_keyword(slug)))
        except HTTPException as exc:
            results.append((slug, {"prediction_available": False, "reason": str(exc.detail)}))
    try:
        return live_keyword_verdict(results)
    except psycopg.Error as exc:
        raise HTTPException(503, detail="V8 kataloğu veritabanından okunamadı.") from exc
