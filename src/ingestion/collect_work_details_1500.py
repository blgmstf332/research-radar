
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

API_KEY = os.getenv("OPENALEX_API_KEY")
API_URL = "https://api.openalex.org/works"

TOPICS_FILE = ROOT / "data/samples/topic_candidates_1500.csv"
RAW_DIR = ROOT / "data/raw/work_details_v6/sample_100"

YEARS = range(2018, 2026)
SAMPLE_SIZE = 100


def fetch_works(session, topic_id, year):
    params = {
        "api_key": API_KEY,
        "filter": (
            f"primary_topic.id:{topic_id},"
            f"publication_year:{year},"
            "type:article|preprint"
        ),
        "sample": SAMPLE_SIZE,
        "seed": 42 + int(topic_id[1:]) + year,
        "per_page": SAMPLE_SIZE,
        "select": (
            "id,publication_year,type,"
            "counts_by_year,primary_topic,is_retracted"
        )
    }

    for attempt in range(5):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=60
            )
        except requests.RequestException:
            if attempt == 4:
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

            time.sleep(2 ** attempt + 1)
            continue

        if response.status_code in (500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue

        response.raise_for_status()

        works = response.json().get("results", [])

        if len(works) > SAMPLE_SIZE:
            raise ValueError("Orneklem siniri asildi.")

        ids = [work.get("id") for work in works]

        if not all(ids) or len(ids) != len(set(ids)):
            raise ValueError("Makale kimliklerinde sorun var.")

        for work in works:
            if work.get("publication_year") != year:
                raise ValueError("Yayin yili uyusmuyor.")

            primary = work.get("primary_topic") or {}
            actual_topic = (
                str(primary.get("id") or "")
                .rstrip("/")
                .split("/")[-1]
            )

            if actual_topic != topic_id:
                raise ValueError("Makale konusu uyusmuyor.")

            if work.get("type") not in ("article", "preprint"):
                raise ValueError("Yayin turu uyusmuyor.")

        return works

    raise RuntimeError(
        f"{topic_id} / {year}: API istegi basarisiz."
    )


def save_jsonl(path, works):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")

    with temp.open("w", encoding="utf-8") as f:
        for work in works:
            f.write(
                json.dumps(work, ensure_ascii=False) + "\n"
            )

    temp.replace(path)


def main(limit):
    if not API_KEY:
        raise ValueError("OPENALEX_API_KEY bulunamadi.")

    topics = pd.read_csv(
        TOPICS_FILE,
        dtype={"topic_id": str}
    )

    if len(topics) != 1500:
        raise ValueError("1500 konu bekleniyor.")

    if topics["topic_id"].nunique() != 1500:
        raise ValueError("Tekrarlanan konu ID var.")

    selected = topics.head(limit)

    new_requests = 0
    cached_files = 0
    total_works = 0

    print("\n=== RESEARCHRADAR V6 WORK COLLECTION ===")
    print("Secilen konu:", len(selected))
    print("Yillik ornek ust siniri:", SAMPLE_SIZE)
    print("Yillar: 2018-2025")

    with requests.Session() as session:
        for i, topic in enumerate(
            selected.itertuples(index=False),
            start=1
        ):
            topic_id = topic.topic_id
            topic_total = 0

            for year in YEARS:
                path = RAW_DIR / f"{topic_id}_{year}.jsonl"

                if path.exists():
                    with path.open(encoding="utf-8") as f:
                        works = [
                            json.loads(line)
                            for line in f
                            if line.strip()
                        ]

                    if len(works) > SAMPLE_SIZE:
                        raise ValueError(
                            f"Gecersiz onbellek: {path}"
                        )

                    cached_files += 1
                else:
                    works = fetch_works(
                        session, topic_id, year
                    )
                    save_jsonl(path, works)

                    new_requests += 1
                    time.sleep(0.3)

                topic_total += len(works)
                total_works += len(works)

            print(
                f"[{i}/{len(selected)}] "
                f"{topic_id}: {topic_total} makale",
                flush=True
            )

    print("\n=== SONUC ===")
    print("Islenen konu:", len(selected))
    print("Yeni API istegi:", new_requests)
    print("Onbellekten kullanilan:", cached_files)
    print("Toplam makale kaydi:", total_works)
    print("Veri klasoru:", RAW_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topics", type=int, default=2)

    args = parser.parse_args()

    if not 1 <= args.topics <= 1500:
        parser.error("--topics 1-1500 arasinda olmali.")

    main(args.topics)
