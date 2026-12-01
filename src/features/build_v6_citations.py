
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

TOPICS_FILE = ROOT / "data/samples/topic_candidates_1500.csv"
RAW_DIR = ROOT / "data/raw/work_details_v6/sample_100"
OUTPUT_FILE = ROOT / "data/processed/topic_year_citations_v6_1500.csv"

topics = pd.read_csv(TOPICS_FILE, dtype={"topic_id": str})

if len(topics) != 1500 or topics["topic_id"].nunique() != 1500:
    raise ValueError("1500 benzersiz konu bekleniyor.")

rows = []
seen_ids = set()
shared_ids = 0

total_works = 0
retracted = 0
future_events = 0
anomalous_events = 0
empty_samples = 0

for i, topic_id in enumerate(topics["topic_id"], start=1):
    for pub_year in range(2018, 2026):
        path = RAW_DIR / f"{topic_id}_{pub_year}.jsonl"

        if not path.exists():
            raise FileNotFoundError(path)

        next_cites = []
        early_cites = []
        file_count = 0
        file_seen_ids = set()
        
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                work = json.loads(line)
                file_count += 1
                total_works += 1

                work_id = work.get("id")

                # Ayni dosyada tekrar olamaz.
                if not work_id or work_id in file_seen_ids:
                    raise ValueError(
                        f"Eksik veya dosya ici tekrar: {work_id}"
                    )

                file_seen_ids.add(work_id)

                # Farkli konulardaki tekrarlar sadece sayilir.
                # Her kayit kendi konu-yil ozelligine katilir.
                if work_id in seen_ids:
                    shared_ids += 1
                else:
                    seen_ids.add(work_id)

                # Makale dogrulamasi
                if int(work["publication_year"]) != pub_year:
                    raise ValueError(
                        f"Yayin yili hatasi: {work_id}"
                    )

                if work.get("type") not in ("article", "preprint"):
                    raise ValueError(
                        f"Yayin turu hatasi: {work_id}"
                    )

                primary = work.get("primary_topic") or {}
                actual_topic = (
                    str(primary.get("id") or "")
                    .rstrip("/")
                    .split("/")[-1]
                )

                if actual_topic != topic_id:
                    raise ValueError(
                        f"Konu uyusmazligi: {work_id}"
                    )

                if work.get("is_retracted") is True:
                    retracted += 1
                    continue

                events = work.get("counts_by_year") or []

                if not isinstance(events, list):
                    raise ValueError(
                        f"Atif formati hatasi: {work_id}"
                    )

                citations = defaultdict(int)

                for event in events:
                    year = int(event["year"])
                    count = int(event["cited_by_count"])

                    if count < 0:
                        raise ValueError(
                            f"Negatif atif: {work_id}"
                        )

                    if year < pub_year:
                        anomalous_events += 1
                        continue

                    if year > 2025:
                        future_events += 1
                        continue

                    citations[year] += count

                # Gelecek yil verisi bilinmeyen
                # 2025 yayinlarindan 2026 ozelligi
                # olusturulmaz.
                if pub_year <= 2024:
                    following = citations.get(
                        pub_year + 1, 0
                    )

                    early = (
                        citations.get(pub_year, 0)
                        + following
                    )

                    next_cites.append(following)
                    early_cites.append(early)


        if file_count > 100:
            raise ValueError(f"Orneklem siniri asildi: {path}")

        if file_count == 0:
            empty_samples += 1

        if pub_year <= 2024:
            rows.append({
                "topic_id": topic_id,
                "year": pub_year + 1,
                "citation_sample_size": len(next_cites),
                "citation_velocity_1y": (
                    mean(next_cites) if next_cites else None
                ),
                "citation_velocity_median": (
                    median(next_cites) if next_cites else None
                ),
                "early_citation_mean": (
                    mean(early_cites) if early_cites else None
                ),
            })

    if i % 100 == 0:
        print(f"[{i}/1500] konu islendi", flush=True)

df = pd.DataFrame(rows)

if len(df) != 10500:
    raise ValueError("10500 atif ozelligi kaydi bekleniyor.")

if df.duplicated(["topic_id", "year"]).any():
    raise ValueError("Tekrarlanan konu-yil kaydi.")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df.sort_values(["topic_id", "year"]).to_csv(
    OUTPUT_FILE,
    index=False,
encoding="utf-8-sig"
)

print("\n=== RESEARCHRADAR V6 ATIF SONUCLARI ===")
print("Okunan makale kaydi:", total_works)
print("Benzersiz makale:", len(seen_ids))
print("Geri cekilmis yayin:", retracted)
print("Bos orneklem dosyasi:", empty_samples)
print("Yayin oncesi atif olayi:", anomalous_events)
print("Dislanan 2026+ atif olayi:", future_events)
print("Olusturulan konu-yil kaydi:", len(df))
print("Atif bilgisi eksik kayit:",
      df["citation_velocity_1y"].isna().sum())

print("\nYillara gore medyan atif hizi:")
print(
    df.groupby("year")["citation_velocity_1y"]
    .median().round(3).to_string()
)
print("Konular arasi tekrar kaydi:", shared_ids)
print("\nKaydedildi:", OUTPUT_FILE)
