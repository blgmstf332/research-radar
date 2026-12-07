
import argparse
import csv
import os
import time
from pathlib import Path

import requests
import psycopg

from src.api.repository import (
    get_topics as db_get_topics,
    fetch_all
)
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("OPENALEX_API_KEY")

TOPICS_FILE = ROOT / "data/samples/topic_candidates_1500.csv"
COUNTS_FILE = ROOT / "data/samples/topic_year_counts_1500.csv"

API_BASE = "https://api.openalex.org"
YEARS = list(range(2016, 2026))


def normalize(text):
    return " ".join(str(text).casefold().split())


def load_local_topic(query):
    try:
        rows = db_get_topics()

    except psycopg.Error as exc:
        raise RuntimeError(
            "Topic verileri veritabanindan alinamadi."
        ) from exc

    topics = [
        {
            key: str(value) if value is not None else ""
            for key, value in row.items()
        }
        for row in rows
    ]

    for topic in topics:
        if (
            normalize(topic["topic_name"]) == normalize(query)
            or normalize(topic["topic_id"]) == normalize(query)
        ):
            return topic

    return None


def local_year_counts(topic_id):
    counts = {year: 0 for year in YEARS}

    try:
        rows = fetch_all(
            """
            SELECT year, publication_count
            FROM public.topic_year_counts
            WHERE topic_id = %s
            ORDER BY year
            """,
            (topic_id,)
        )

    except psycopg.Error as exc:
        raise RuntimeError(
            "Yillik yayin verileri veritabanindan alinamadi."
        ) from exc

    for row in rows:
        counts[int(row["year"])] = int(
            row["publication_count"]
        )

    return counts


def api_get(session, endpoint, params):
    params = dict(params)

    if API_KEY:
        params["api_key"] = API_KEY

    for attempt in range(4):
        try:
            response = session.get(
                API_BASE + endpoint,
                params=params,
                timeout=45
            )
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
            continue

        if response.status_code == 429:
            try:
                reason = response.json().get("reason", "")
            except ValueError:
                reason = ""

            if reason == "daily_budget":
                raise RuntimeError(
                    "OpenAlex gunluk API kotasi doldu."
                )

            if attempt == 3:
                response.raise_for_status()

            time.sleep(2 ** attempt + 1)
            continue

        if response.status_code in (500, 502, 503, 504):
            if attempt == 3:
                response.raise_for_status()
            time.sleep(2 ** attempt)
            continue

        response.raise_for_status()
        return response.json()

    raise RuntimeError("OpenAlex istegi basarisiz.")


def search_openalex_topic(session, query):
    data = api_get(
        session,
        "/topics",
        {
            "search": query,
            "per_page": 5,
        }
    )

    candidates = data.get("results", [])

    print("\n=== OPENALEX KONU ADAYLARI ===")

    if not candidates:
        print("Dogrudan konu eslesmesi bulunamadi.")

    for item in candidates:
        name = item.get("display_name", "")
        topic_id = item.get("id", "").split("/")[-1]

        print(f"{topic_id}: {name}")

    # Benzer isimli bir konuyu otomatik secmiyoruz.
    # Yalnizca birebir isim eslesmesini kabul ediyoruz.
    for item in candidates:
        if normalize(item.get("display_name", "")) == normalize(query):
            return item

    return None


def remote_year_counts(session, query, topic=None):
    if topic is not None:
        topic_id = topic["id"].split("/")[-1]

        params = {
            "filter": (
                f"primary_topic.id:{topic_id},"
                "publication_year:2016-2025,"
                "type:article|preprint"
            ),
            "group_by": "publication_year",
            "per_page": 100,
        }

        source = "OpenAlex primary_topic"

    else:
        params = {
            "search.title": (
                f'"{query.strip()}"'
                if len(query.split()) > 1 else query.strip()
            ),
            "filter": (
                "publication_year:2016-2025,"
                "type:article|preprint"
            ),
            "group_by": "publication_year",
            "per_page": 100,
        }

        source = "OpenAlex baslik aramasi (dar kapsam)"

    data = api_get(session, "/works", params)

    counts = {year: 0 for year in YEARS}

    for item in data.get("group_by", []):
        year = int(item["key"])

        if year in counts:
            counts[year] = int(item["count"])

    total = int(data.get("meta", {}).get("count", 0))

    if sum(counts.values()) != total:
        raise ValueError(
            "OpenAlex yillik sayim toplami uyusmuyor."
        )

    return counts, source


def analyze(counts, source):
    total = sum(counts.values())
    active_years = sum(count > 0 for count in counts.values())

    print("\n=== YILLIK YAYIN DAGILIMI ===")
    print("Veri kaynagi:", source)

    for year in YEARS:
        print(f"{year}: {counts[year]} yayin")

    print("\n=== VERI YETERLILIGI ===")
    print("Toplam yayin:", total)
    print("Yayin bulunan yil:", active_years, "/ 10")

    if total == 0:
        status = "YAYIN BULUNAMADI"
        explanation = (
            "Bu sorguyla OpenAlex'te yayin bulunamadi. "
            "Bu, konunun kesinlikle populer olmadigini kanitlamaz."
        )

    elif total < 100 or active_years < 4:
        status = "SINIRLI GECMIS VERI"
        explanation = (
            "Konu yeni gelisiyor olabilir veya arama kapsaminda "
            "yeterli tarihsel veri bulunmuyor."
        )

    else:
        status = "TREND ANALIZINE UYGUN"
        explanation = (
            "Eslesen yayinlarin yillik trendi incelenebilir. "
            "ML tahmini icin atif ozellikleri ve model uyumu "
            "ayrica dogrulanmalidir."
        )

    print("Durum:", status)
    print("Aciklama:", explanation)

    previous = counts[2024]
    current = counts[2025]

    if previous > 0:
        growth = (current - previous) / previous * 100
        print(f"2024 -> 2025 buyume: %{growth:.2f}")
    else:
        print("2024 -> 2025 buyume: hesaplanamiyor")

    print("\nML tahmini: HENUZ URETILMEDI")


def main(query):
    if not query.strip():
        raise ValueError("Arastirma konusu bos olamaz.")

    if len(query) > 150:
        raise ValueError("Konu ifadesi cok uzun.")

    print("\n=== RESEARCHRADAR DINAMIK ARASTIRMA ===")
    print("Sorgu:", query)

    local = load_local_topic(query)

    if local is not None:
        print("\nKayitli 1500 konu arasinda bulundu.")
        print("Konu:", local["topic_name"])
        print("ID:", local["topic_id"])

        counts = local_year_counts(local["topic_id"])
        analyze(counts, "V6 yerel veri")
        return

    print("\nYerel kayitlarda bulunamadi.")
    print("OpenAlex aramasi baslatiliyor...")

    with requests.Session() as session:
        topic = search_openalex_topic(session, query)

        counts, source = remote_year_counts(
            session, query, topic
        )

        if topic:
            print("\nTam OpenAlex konu eslesmesi bulundu:")
            print(topic.get("display_name", ""))
        else:
            print(
                "\nTam OpenAlex konusu bulunamadi."
                "\nYayinlar anahtar kelimeyle arandi."
            )

        analyze(counts, source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        type=str,
        required=True
    )

    args = parser.parse_args()
    main(args.query)
