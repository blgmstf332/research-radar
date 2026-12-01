"""ResearchRadar: OpenAlex query-result and citation audit.

Copy to src/ingestion/audit_dynamic_query.py in an existing ResearchRadar checkout.
Uses the existing dynamic_topic_research.py API client and config.
Read-only: does not modify the database, model or dashboard.
"""

import argparse
import statistics
from datetime import datetime, timezone

import requests

from src.ingestion.dynamic_topic_research import (
    api_get,
    load_local_topic,
    search_openalex_topic,
)

AUDIT_YEARS = (2022, 2023, 2024, 2025)
MAX_WORKS_PER_YEAR = 8
CITATION_CUTOFF = 2025


def get_query_mode(session, query):
    local = load_local_topic(query)
    if local is not None:
        return "primary_topic", str(local["topic_id"]), local["topic_name"]

    topic = search_openalex_topic(session, query)
    if topic is not None:
        return (
            "primary_topic",
            topic["id"].split("/")[-1],
            topic.get("display_name", query),
        )

    return "title", query, query


def get_work_samples(session, mode, topic_or_query, year, n):
    params = {
        "filter": f"publication_year:{year},type:article|preprint",
        "sample": n,
        "seed": 42 + year,
        "per_page": n,
        "select": (
            "id,display_name,publication_year,doi,"
            "cited_by_count,counts_by_year,primary_topic"
        ),
    }

    if mode == "primary_topic":
        params["filter"] += f",primary_topic.id:{topic_or_query}"
    else:
        params["search.title"] = (
            f'"{topic_or_query.strip()}"'
            if len(topic_or_query.split()) > 1 else topic_or_query.strip()
        )

    return api_get(session, "/works", params)


def get_year_count(session, mode, topic_or_query, year):
    # Count separately: random sampling may alter result metadata.
    params = {
        "filter": f"publication_year:{year},type:article|preprint",
        "per_page": 1,
        "select": "id",
    }
    if mode == "primary_topic":
        params["filter"] += f",primary_topic.id:{topic_or_query}"
    else:
        params["search.title"] = (
            f'"{topic_or_query.strip()}"'
            if len(topic_or_query.split()) > 1 else topic_or_query.strip()
        )

    return int(api_get(session, "/works", params)["meta"]["count"])


def pre_cutoff_citations(work, cutoff=CITATION_CUTOFF):
    history = work.get("counts_by_year")
    if history is None:
        return None

    return sum(
        int(item.get("cited_by_count") or 0)
        for item in history
        if int(item.get("year") or 0) <= cutoff
    )


def audit(query, per_year=MAX_WORKS_PER_YEAR):
    if not (2 <= len(query.strip()) <= 150):
        raise ValueError("Konu 2-150 karakter uzunlugunda olmali.")
    if not (1 <= per_year <= 25):
        raise ValueError("--per-year 1-25 arasinda olmali.")

    with requests.Session() as session:
        mode, term, matched_name = get_query_mode(session, query.strip())

        print("\n=== OPENALEX MAKALE VE ATIF DENETIMI ===")
        print("Veri cekim zamani (UTC):", datetime.now(timezone.utc).isoformat())
        print("Sorgu:", query.strip())
        print("Eslesen konu:", matched_name)
        print("Arama yontemi:", mode)
        print("Yillar:", ", ".join(map(str, AUDIT_YEARS)))
        print("Her yil icin rastgele ornek sayisi: en fazla", per_year)
        print("Orneklem sabitligi: seed (OpenAlex indeks degisirse sonuc degisebilir)")

        for year in AUDIT_YEARS:
            count = get_year_count(session, mode, term, year)
            data = get_work_samples(session, mode, term, year, per_year)
            works = data.get("results") or []

            print(f"\n--- {year}: indekslenen yayin={count}, ornek={len(works)} ---")
            if not works:
                print("Bu yil icin ornek makale yok.")
                continue

            current_cites = [
                int(work.get("cited_by_count") or 0)
                for work in works
            ]
            historical_cites = [
                pre_cutoff_citations(work)
                for work in works
            ]
            historical_present = [
                value for value in historical_cites if value is not None
            ]

            print(
                "Ornek medyan atif (bugunku toplam):",
                round(statistics.median(current_cites), 2),
            )
            if historical_present:
                print(
                    f"Ornek medyan atif ({CITATION_CUTOFF} sonuna kadar):",
                    round(statistics.median(historical_present), 2),
                )

            print("NOT: Bu medyanlar yalnizca ORNEKLEM icindir, tum konu icin degil.")

            for index, work in enumerate(works, 1):
                title = work.get("display_name") or "(Baslik eksik)"
                primary = work.get("primary_topic") or {}
                primary_name = primary.get("display_name", "Bilinmiyor")
                doi = work.get("doi") or "DOI yok"
                cited = int(work.get("cited_by_count") or 0)
                historical = pre_cutoff_citations(work)
                works_url = work.get("id", "")

                print(f"{index:02d}. {title}")
                print(f"    OpenAlex: {works_url}")
                print(f"    DOI: {doi}")
                print(f"    Primary topic: {primary_name}")
                print(
                    "    Atif (bugun / 2025 sonuna kadar):",
                    f"{cited} / {historical if historical is not None else 'bilinmiyor'}",
                )

        print("\n=== YORUMLAMA KURALLARI ===")
        print("1) Baslik ve konu alanina bakarak sorguyla ilgililigini denetle.")
        print("2) Current cited_by_count 2026 atiflarini da icerebilir.")
        print("3) Bu arac tum makaleleri indirmez; kucuk rastgele ornekler alir.")
        print("4) Ornek atif medyani, tum yayinlarin toplam atif sayisi DEGILDIR.")
        print("5) Eksik/yanlis metaveri ve OpenAlex kapsami sonucu etkileyebilir.")
        print("6) Hicbir ML modeli degistirilmedi ve tahmin uretilmedi.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OpenAlex arama ilgililigi ve atif verisi orneklem denetimi"
    )
    parser.add_argument("--query", required=True)
    parser.add_argument("--per-year", type=int, default=MAX_WORKS_PER_YEAR)
    args = parser.parse_args()
    audit(args.query, args.per_year)
