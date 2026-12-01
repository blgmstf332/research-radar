"""ResearchRadar: sampled citation analysis for existing and free-text topics.

Place at: src/ingestion/dynamic_citations.py
Run at project root:
    python -m src.ingestion.dynamic_citations --query "touchpad"

Read-only. Reuses the same OpenAlex search configuration as the existing
src.ingestion.audit_dynamic_query module. Deliberately does not produce ML
predictions, total-topic citation counts, or calibrated confidence scores.
"""

import argparse
import statistics
from collections import Counter
from datetime import datetime, timezone

import requests

from src.ingestion.audit_dynamic_query import (
    get_query_mode,
    get_work_samples,
    get_year_count,
    pre_cutoff_citations,
)

YEARS = (2022, 2023, 2024, 2025)
MAX_SAMPLE = 25


def citation_report(query: str, per_year: int = MAX_SAMPLE) -> dict:
    query = query.strip()
    if not 2 <= len(query) <= 150:
        raise ValueError("Konu ifadesi 2-150 karakter olmali.")
    if not 1 <= per_year <= MAX_SAMPLE:
        raise ValueError(f"--per-year 1-{MAX_SAMPLE} arasinda olmali.")

    result = {
        "query": query,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "citation_cutoff_year": 2025,
        "years": [],
    }

    with requests.Session() as session:
        mode, term, matched_name = get_query_mode(session, query)
        result["mode"] = mode
        result["matched_name"] = matched_name

        for year in YEARS:
            count = get_year_count(session, mode, term, year)
            if count < 0:
                raise ValueError("Gecersiz OpenAlex yayin sayisi.")

            works = []
            if count:
                sample_response = get_work_samples(
                    session, mode, term, year, min(per_year, count)
                )
                works = sample_response.get("results") or []

            current = [int(w.get("cited_by_count") or 0) for w in works]
            historical = [pre_cutoff_citations(w) for w in works]
            historical_present = [v for v in historical if v is not None]
            topics = Counter(
                (w.get("primary_topic") or {}).get("display_name") or "Bilinmiyor"
                for w in works
            )

            record = {
                "year": year,
                "indexed_publications": count,
                "sample_size": len(works),
                "sample_covers_all": bool(count and len(works) == count),
                "sample_median_citations_current": (
                    statistics.median(current) if current else None
                ),
                "sample_median_citations_through_2025": (
                    statistics.median(historical_present)
                    if historical_present else None
                ),
                "historical_counts_available": len(historical_present),
                "primary_topic_examples": topics.most_common(3),
                "sample_articles": [
                    {
                        "title": w.get("display_name") or "(Baslik eksik)",
                        "openalex_url": w.get("id"),
                        "primary_topic": (
                            (w.get("primary_topic") or {}).get("display_name")
                        ),
                        "citations_current": int(w.get("cited_by_count") or 0),
                        "citations_through_2025": pre_cutoff_citations(w),
                    }
                    for w in works[:3]
                ],
            }
            result["years"].append(record)

    return result


def print_report(report: dict) -> None:
    print("\n=== RESEARCHRADAR DINAMIK ATIF RAPORU ===")
    print("Sorgu:", report["query"])
    print("Eslesen ad:", report["matched_name"])
    print("Arama yontemi:", report["mode"])
    print("Veri cekimi (UTC):", report["retrieved_at_utc"])
    print("Atif bilgi kesim yili:", report["citation_cutoff_year"])

    print("\nYil   Yayin  Ornek  Medyan atif (bugun)  Medyan atif (2025 sonuna kadar)")
    for row in report["years"]:
        def shown(value):
            return "-" if value is None else str(value)

        print(
            f"{row['year']}  {row['indexed_publications']:5d}  "
            f"{row['sample_size']:5d}  "
            f"{shown(row['sample_median_citations_current']):>19}  "
            f"{shown(row['sample_median_citations_through_2025']):>30}"
        )
        if row["indexed_publications"]:
            if row["sample_covers_all"]:
                print("   Kapsam: bu yildaki eslesen yayinlarin tamami ornekleme girdi.")
            else:
                print("   Kapsam: yalnizca orneklem; tum yayinlarin atif toplami degil.")
            print(
                "   Baslica OpenAlex primary_topic etiketleri:",
                "; ".join(f"{name} ({n})" for name, n in row["primary_topic_examples"]),
            )
            for item in row["sample_articles"]:
                print("   -", item["title"])
        else:
            print("   Bu yilda baslik eslesmesi bulunmadi.")

    print("\nNOTLAR:")
    print("- Bu rapor atiflarin ORNEKLEM medyanlarini gosterir, toplam atif sayisini degil.")
    print("- Basliginda kelime gecen her yayin ayni akademik alt alana ait olmayabilir.")
    print("- Yeni yayinlar daha az atif alma suresine sahiptir: yillik medyanlari dogrudan karsilastirmayin.")
    print("- 2025 kesim tarihi bilgisi counts_by_year uzerinden hesaplanir; indeks revizyonlari mumkundur.")
    print("- Serbest metin verileri V6 primary_topic modeline dogrudan verilmez.")
    print("- MODEL VE VERI DOSYALARI DEGISTIRILMEDI.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--per-year", type=int, default=MAX_SAMPLE)
    args = parser.parse_args()
    print_report(citation_report(args.query, args.per_year))
