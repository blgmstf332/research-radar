
import argparse
import csv
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

from collect_yearly_counts_500 import (
    API_KEY,
    YEARS,
    fetch_year_counts,
)

ROOT = Path(__file__).resolve().parents[2]

TOPICS_FILE = ROOT / "data/samples/topic_candidates_1500.csv"
OLD_TOPICS_FILE = ROOT / "data/samples/topic_candidates_500.csv"

PROGRESS_FILE = (
    ROOT / "data/processed/topic_year_counts_1500_progress.csv"
)
OUTPUT_FILE = ROOT / "data/samples/topic_year_counts_1500.csv"

DOMAINS = [
    "Health Sciences",
    "Life Sciences",
    "Physical Sciences",
    "Social Sciences",
]

COLUMNS = [
    "topic_id",
    "topic_name",
    "domain",
    "field",
    "subfield",
    "year",
    "publication_count",
    "retrieved_at_utc",
]


def read_csv(path):
    if not path.exists():
        return []

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")

    with temp.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    temp.replace(path)


def main(limit):
    if not API_KEY:
        raise ValueError("OPENALEX_API_KEY bulunamadi.")

    topics = read_csv(TOPICS_FILE)
    old_topics = read_csv(OLD_TOPICS_FILE)

    ids = [row["topic_id"] for row in topics]
    old_ids = [row["topic_id"] for row in old_topics]

    if len(topics) != 1500 or len(set(ids)) != 1500:
        raise ValueError("1500 benzersiz konu bekleniyor.")

    if ids[:500] != old_ids:
        raise ValueError("Mevcut 500 konu sirasi degismis.")

    distribution = Counter(row["domain"] for row in topics)

    if any(distribution[d] != 375 for d in DOMAINS):
        raise ValueError("Bilim alani dagilimi hatali.")

    progress = read_csv(PROGRESS_FILE)

    keys = [
        (row["topic_id"], int(row["year"]))
        for row in progress
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Checkpoint icinde tekrar var.")

    if any(
        topic_id not in ids or year not in YEARS
        for topic_id, year in keys
    ):
        raise ValueError("Checkpoint kaydi gecersiz.")

    existing_keys = set(keys)

    completed = {
        topic_id
        for topic_id in ids
        if all(
            (topic_id, year) in existing_keys
            for year in YEARS
        )
    }

    # Tamamlanmamis konu kayitlarini yeniden sorgula.
    progress = [
        row for row in progress
        if row["topic_id"] in completed
    ]

    print("Toplam konu:", len(topics))
    print("Onceden tamamlanan:", len(completed))
    print("Bu calismada kontrol edilecek:", limit)

    with requests.Session() as session:
        for i, topic in enumerate(topics[:limit], start=1):
            topic_id = topic["topic_id"]

            if topic_id in completed:
                print(f"[{i}/{limit}] {topic_id}: mevcut")
                continue

            counts = fetch_year_counts(session, topic_id)

            retrieved_at = datetime.now(
                timezone.utc
            ).isoformat(timespec="seconds")

            for year in sorted(YEARS):
                progress.append({
                    "topic_id": topic_id,
                    "topic_name": topic["topic_name"],
                    "domain": topic["domain"],
                    "field": topic["field"],
                    "subfield": topic["subfield"],
                    "year": year,
                    "publication_count": counts[year],
                    "retrieved_at_utc": retrieved_at,
                })

            completed.add(topic_id)
            save_csv(PROGRESS_FILE, progress)

            print(
                f"[{i}/{limit}] {topic_id}: "
                "10 yil tamamlandi",
                flush=True
            )

            time.sleep(0.2)

    print("\nTamamlanan konu:", len(completed))
    print("Toplam kayit:", len(progress))
    print("Checkpoint:", PROGRESS_FILE)

    if len(completed) == 1500:
        order = {
            topic_id: i
            for i, topic_id in enumerate(ids)
        }

        progress.sort(
            key=lambda row: (
                order[row["topic_id"]],
                int(row["year"])
            )
        )

        if len(progress) != 15000:
            raise ValueError("15000 kayit bekleniyor.")

        save_csv(OUTPUT_FILE, progress)
        print("\nV6 YILLIK YAYIN DOSYASI HAZIR:")
        print(OUTPUT_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=3
    )

    args = parser.parse_args()

    if not 1 <= args.limit <= 1500:
        parser.error("--limit 1-1500 arasinda olmali.")

    main(args.limit)
