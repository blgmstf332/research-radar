import psycopg
import requests

from fastapi import FastAPI, HTTPException, Query

from src.api.repository import (
    get_topics as db_get_topics,
    get_topic_year_counts,
    get_topic_scores
)

from src.ingestion.dynamic_topic_research import (
    YEARS,
    load_local_topic,
    local_year_counts,
    search_openalex_topic,
    remote_year_counts,
)

from src.ingestion.dynamic_citations import citation_report


app = FastAPI(
    title="ResearchRadar API",
    description="Akademik arastirma trendleri analiz sistemi",
    version="1.0.0"
)


# 1. API saglik kontrolu
@app.get("/health")
def health():
    return {
        "status": "ok",
        "project": "ResearchRadar",
        "message": "API basariyla calisiyor"
    }


# 2. Tum arastirma konularini listele
@app.get("/topics")
def get_topics():

    try:
        rows = db_get_topics()

    except psycopg.Error:
        raise HTTPException(
            status_code=503,
            detail="Arastirma konulari veritabanindan alinamadi."
        )

    # Eski CSV tabanli API veri tiplerini koru
    topics = [
        {
            key: str(value) if value is not None else ""
            for key, value in row.items()
        }
        for row in rows
    ]

    return {
        "total": len(topics),
        "topics": topics
    }


# 3. Secilen konunun yillik yayin trendini getir
@app.get("/trends/{topic_id}")
def get_topic_trends(topic_id: str):

    topic_id = topic_id.strip().upper()

    try:
        topic_rows = get_topic_year_counts(topic_id)

    except psycopg.Error:
        raise HTTPException(
            status_code=503,
            detail="Yillik yayin verileri veritabanindan alinamadi."
        )

    if not topic_rows:
        raise HTTPException(
            status_code=404,
            detail=f"{topic_id} konusuna ait veri bulunamadi."
        )

    # Verileri yila gore sirala
    topic_rows.sort(key=lambda row: int(row["year"]))

    yearly_data = []
    previous_count = None

    for row in topic_rows:

        year = int(row["year"])
        count = int(row["publication_count"])

        # Ilk yil icin onceki yil olmadigindan
        # buyume orani hesaplanamaz.
        growth_pct = None

        if previous_count is not None and previous_count > 0:
            growth_pct = round(
                (count - previous_count)
                / previous_count * 100,
                2
            )

        yearly_data.append({
            "year": year,
            "publication_count": count,
            "growth_pct": growth_pct
        })

        previous_count = count

    return {
        "topic_id": topic_id,
        "total_years": len(yearly_data),
        "yearly_data": yearly_data
    }


# 4. Research Emergence Score siralamasi
@app.get("/scores")
def get_scores(year: int = 2025, limit: int = 10):

    if year < 2019 or year > 2025:
        raise HTTPException(
            status_code=400,
            detail="Skor yili 2019-2025 arasinda olmali."
        )

    if limit < 1 or limit > 500:
        raise HTTPException(
            status_code=400,
            detail="Limit 1-500 arasinda olmali."
        )

    try:
        # V5 katalogunda en fazla 500 Topic bulunuyor.
        scores = get_topic_scores(year, 500)

    except psycopg.Error:
        raise HTTPException(
            status_code=503,
            detail="Emergence Score verileri veritabanindan alinamadi."
        )

    return {
        "year": year,
        "total_scored": len(scores),
        "returned": min(limit, len(scores)),
        "scores": scores[:limit]
    }


# 5. Dinamik akademik konu arastirmasi
@app.get("/research")
def research_topic(
    query: str = Query(
        ...,
        min_length=2,
        max_length=150
    )
):
    query = query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Arastirma konusu bos olamaz."
        )

    topic_id = None
    topic_name = query
    matched_topic = False

    try:
        # 1. Once kayitli 1500 konuya bak
        local = load_local_topic(query)

        if local is not None:
            topic_id = local["topic_id"]
            topic_name = local["topic_name"]
            matched_topic = True

            counts = local_year_counts(topic_id)
            source = "local_v6"

        else:
            # 2. Kayitli degilse OpenAlex'e git
            with requests.Session() as session:
                topic = search_openalex_topic(
                    session, query
                )

                counts, source_type = remote_year_counts(
                    session,
                    query,
                    topic
                )

            if topic is not None:
                topic_id = topic["id"].split("/")[-1]
                topic_name = topic["display_name"]
                matched_topic = True
                source = "openalex_topic"

            else:
                source = "openalex_title_search"

    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Yerel arastirma veri dosyasi bulunamadi."
        )

    except requests.HTTPError as exc:
        status = (
            exc.response.status_code
            if exc.response is not None else None
        )

        if status in (401, 403, 429):
            raise HTTPException(
                status_code=503,
                detail="OpenAlex erisimi veya API kotasi sorunu."
            )

        raise HTTPException(
            status_code=502,
            detail="OpenAlex servisinden hatali yanit alindi."
        )

    except requests.RequestException:
        raise HTTPException(
            status_code=502,
            detail="OpenAlex baglantisi kurulamadi."
        )

    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="OpenAlex istegi tamamlanamadi."
        )

    except ValueError:
        raise HTTPException(
            status_code=502,
            detail="Akademik yayin verileri dogrulanamadi."
        )

    # 3. Yillik verileri hazirla
    yearly_data = []
    previous_count = None

    for year in YEARS:
        count = int(counts.get(year, 0))

        growth_pct = None

        if previous_count is not None and previous_count > 0:
            growth_pct = round(
                (count - previous_count)
                / previous_count * 100,
                2
            )

        yearly_data.append({
            "year": year,
            "publication_count": count,
            "growth_pct": growth_pct
        })

        previous_count = count

    total = sum(int(counts.get(y, 0)) for y in YEARS)

    active_years = sum(
        int(counts.get(y, 0)) > 0 for y in YEARS
    )

    # 4. Gecici veri yeterliligi kontrolu
    if total == 0:
        data_status = "no_publications"
        message = (
            "Bu arama kapsaminda yayin bulunamadi. "
            "Bu sonuc konunun populer olmadigini "
            "tek basina kanitlamaz."
        )

    elif total < 100 or active_years < 4:
        data_status = "limited_data"
        message = (
            "Gecmis yayin verileri sinirli. "
            "Konu yeni gelisiyor olabilir."
        )

    else:
        data_status = "trend_available"
        message = (
            "Yayin trendi incelenebilir. "
            "ML tahmini icin ek dogrulama gerekiyor."
        )

    return {
        "query": query,
        "topic_id": topic_id,
        "topic_name": topic_name,
        "matched_topic": matched_topic,
        "source": source,
        "total_publications": total,
        "active_years": active_years,
        "data_status": data_status,
        "message": message,
        "latest_growth_pct": yearly_data[-1]["growth_pct"],
        "yearly_data": yearly_data,
        "prediction": None,
        "prediction_status": "not_yet_supported"
    }


# 6. Dinamik atif analizi endpoint'i
@app.get("/research/citations")
def research_citations(
    query: str = Query(..., min_length=2, max_length=150),
    per_year: int = Query(25, ge=1, le=25)
):
    try:
        return citation_report(
            query=query,
            per_year=per_year
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except requests.HTTPError as error:
        raise HTTPException(
            status_code=502,
            detail="OpenAlex API istegi basarisiz."
        )

    except requests.RequestException:
        raise HTTPException(
            status_code=502,
            detail="OpenAlex baglanti hatasi."
        )

    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="OpenAlex API erisimi gecici olarak kullanilamiyor."
        )


# V6: kayitli 1500 konu icin deneysel 2026 tahminleri
from src.api.v6_predictions import router as v6_predictions_router

app.include_router(v6_predictions_router)


# V2: Topic / Keyword ayristirmali arastirma
# (mevcut /research korunur)
from src.api.research_resolution_v2 import router as research_resolution_router

app.include_router(research_resolution_router)


# V6: kayitli olmayan OpenAlex Topic deneysel tahmin
from src.api.dynamic_topic_v6 import router as dynamic_topic_v6_router

app.include_router(dynamic_topic_v6_router)


# V7: Read-only experimental Keyword ranking
from src.api.v7_keyword_predictions import router as v7_keyword_router

app.include_router(v7_keyword_router)


# OpenAlex taxonomy bridge (read-only)
from src.api.research_search_bridge import router as research_search_bridge_router

app.include_router(research_search_bridge_router)


# ResearchRadar: classified options for
# compound/zero-hit research searches
from src.api.research_semantic_suggestions import router as rr_related_router

app.include_router(rr_related_router)


# V8: gated final Keyword breakout model; V6/V7 preserved
from src.api.v8_keyword_predictions import router as v8_keyword_router

app.include_router(v8_keyword_router)

# V6 yukselen konu siralamalari (Computer Science ve tum alanlar)
from src.api.rising_topics import router as rising_topics_router

app.include_router(rising_topics_router)


# V8 yukselen keyword siralamalari (Computer Science ve tum alanlar)
from src.api.rising_keywords import router as rising_keywords_router

app.include_router(rising_keywords_router)
