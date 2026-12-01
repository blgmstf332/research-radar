
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from expand_topics_500 import (
    DOMAINS,
    MIN_WORKS,
    SEED,
    download_topic_catalog,
)

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data/samples/topic_candidates_500.csv"
OUTPUT_FILE = ROOT / "data/samples/topic_candidates_1500.csv"

TARGET_PER_DOMAIN = 375
EXPECTED_EXISTING = 500
EXPECTED_TOTAL = 1500


def read_existing():
    with INPUT_FILE.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    ids = [row["topic_id"] for row in rows]

    if len(rows) != EXPECTED_EXISTING:
        raise ValueError("500 mevcut konu bekleniyor.")

    if len(set(ids)) != EXPECTED_EXISTING:
        raise ValueError("Tekrarlanan konu ID bulundu.")

    counts = Counter(row["domain"] for row in rows)

    for domain in DOMAINS:
        if counts[domain] != 125:
            raise ValueError(
                f"{domain}: 125 mevcut konu bekleniyor."
            )

    return rows


def select_1500(existing, catalog):
    selected = list(existing)
    used_ids = {row["topic_id"] for row in selected}

    rng = random.Random(SEED)
    candidates = defaultdict(list)

    for topic in catalog:
        if topic["topic_id"] in used_ids:
            continue

        if topic["works_count"] < MIN_WORKS:
            continue

        if not topic["field"]:
            continue

        candidates[
            (topic["domain"], topic["field"])
        ].append(topic)

    for key in sorted(candidates):
        candidates[key].sort(
            key=lambda item: item["topic_id"]
        )
        rng.shuffle(candidates[key])

    for domain in DOMAINS:
        domain_rows = [
            row for row in selected
            if row["domain"] == domain
        ]

        field_counts = Counter(
            row["field"] for row in domain_rows
        )

        while len(domain_rows) < TARGET_PER_DOMAIN:
            available_fields = [
                field
                for d, field in candidates
                if d == domain and candidates[(d, field)]
            ]

            if not available_fields:
                raise RuntimeError(
                    f"{domain}: Yeterli yeni konu yok."
                )

            chosen_field = min(
                available_fields,
                key=lambda f: (field_counts[f], f)
            )

            topic = candidates[
                (domain, chosen_field)
            ].pop()

            selected.append(topic)
            domain_rows.append(topic)
            used_ids.add(topic["topic_id"])
            field_counts[chosen_field] += 1

    if len(selected) != EXPECTED_TOTAL:
        raise RuntimeError("1500 konu olusturulamadi.")

    if len(used_ids) != EXPECTED_TOTAL:
        raise RuntimeError("Tekrarlanan konu ID var.")

    return selected


def main():
    existing = read_existing()

    print("Mevcut konular:", len(existing))
    print("OpenAlex konu katalogu indiriliyor...")

    catalog = download_topic_catalog()
    selected = select_1500(existing, catalog)

    columns = [
        "topic_id",
        "topic_name",
        "domain",
        "field",
        "subfield",
        "works_count",
    ]

    OUTPUT_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Eski 500 konuyu koruyarak yeni dosyaya yaz.
    with OUTPUT_FILE.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(selected)

    print("\n=== RESEARCHRADAR V6 ===")
    print("Toplam konu:", len(selected))
    print("Korunan eski konu:", len(existing))
    print("Eklenen yeni konu:", len(selected) - len(existing))

    print("\nBilim alani dagilimi:")
    for domain, count in sorted(
        Counter(row["domain"] for row in selected).items()
    ):
        print(f"{domain}: {count}")

    print("\nKaydedildi:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
