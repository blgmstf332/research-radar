"""ResearchRadar v2: explicit local Topic / OpenAlex Topic / Keyword / title resolution."""
from __future__ import annotations

import requests
from fastapi import APIRouter, HTTPException, Query

from src.ingestion.resolve_research_query import (
    fetch_counts,
    key_terms,
    resolve,
    title_search_scope,
)
from src.ingestion.dynamic_topic_research import YEARS

router = APIRouter(tags=["Dynamic academic research V2"])


@router.get("/research/resolve")
def research_resolve(query: str = Query(..., min_length=2, max_length=150)):
    query = query.strip()
    if len(query) < 2:
        raise HTTPException(status_code=400, detail="En az iki karakter girin.")

    try:
        with requests.Session() as session:
            found = resolve(session, query)
            counts = fetch_counts(session, found)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="Yerel akademik veri dosyasi bulunamadi."
        ) from exc
    except requests.HTTPError as exc:
        code = exc.response.status_code if exc.response is not None else None
        if code in (401, 403, 429):
            raise HTTPException(
                status_code=503, detail="OpenAlex API kimlik veya kota sorunu."
            ) from exc
        raise HTTPException(status_code=502, detail="OpenAlex API yaniti basarisiz.") from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="OpenAlex baglanti hatasi.") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail="OpenAlex gecici olarak kullanilamiyor.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=502, detail="Yayin verileri dogrulanamadi.") from exc

    counts = {year: int(counts.get(year, 0)) for year in YEARS}
    total = sum(counts.values())
    active_years = sum(count > 0 for count in counts.values())
    yearly_data = []
    previous = None
    for year in YEARS:
        count = counts[year]
        growth = None
        if previous is not None and previous > 0:
            growth = round((count - previous) * 100 / previous, 2)
        yearly_data.append({
            "year": year,
            "publication_count": count,
            "growth_pct": growth,
        })
        previous = count

    if total == 0:
        status = "no_publications"
        message = (
            "OpenAlex sorgusunda yayin bulunamadi; bu sonuc konunun kesinlikle "
            "populer olmadigini kanitlamaz."
        )
    elif total < 100 or active_years < 4:
        status = "limited_data"
        message = "Yayin gecmisi sinirli; konu yeni gelisiyor olabilir."
    else:
        status = "trend_available"
        message = "Yayin gecmisi incelenebilir; model tahmini icin ek kontrol gerekir."

    is_topic = found.mode in ("local_topic", "openalex_topic")
    is_title = found.mode == "title_search"
    return {
        "query": found.query,
        "topic_name": found.matched_name,
        "topic_id": found.entity_id if is_topic else None,
        "keyword_id": found.entity_id if found.mode == "openalex_keyword" else None,
        "match_type": found.mode,
        "source": found.mode,
        "matched_topic": is_topic,
        "matched_keyword": found.mode == "openalex_keyword",
        "candidate_topics": [
            {"topic_id": tid, "topic_name": name}
            for tid, name in found.candidates
        ],
        "title_search_scope": title_search_scope(found.query) if is_title else None,
        "search_terms": key_terms(found.query) if is_title else None,
        "total_publications": total,
        "active_years": active_years,
        "data_status": status,
        "message": message,
        "latest_growth_pct": yearly_data[-1]["growth_pct"],
        "yearly_data": yearly_data,
        "prediction": None,
        "prediction_status": (
            "use_existing_v6_endpoint" if found.mode == "local_topic"
            else "topic_features_required" if found.mode == "openalex_topic"
            else "incompatible_with_v6_primary_topic_model"
        ),
        "prediction_note": (
            "Keyword/title arama istatistikleri primary_topic temelli V6 modele "
            "dogrudan girdi olarak verilemez."
        ),
    }
