

# Run this script from the repository root.
from pathlib import Path as _RRPath
import sys as _rr_sys
_rr_root = _RRPath(__file__).resolve().parents[1]
if _RRPath.cwd().resolve() != _rr_root:
    raise SystemExit("Run from ResearchRadar root.")
_rr_sys.path.insert(0, str(_rr_root))

import json
from pathlib import Path
from collections import Counter
import pandas as pd

DATA_DIR = Path("data/raw/work_details_v6/sample_100")

files = list(DATA_DIR.rglob("*.jsonl"))

records = []
errors = 0
topic_counts = Counter()
year_counts = Counter()
schemas = Counter()
empty_files = 0

for file in files:
    file_count = 0
    topic = file.stem.rsplit("_", 1)[0]

    with open(file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            try:
                record = json.loads(line)

                if not isinstance(record, dict):
                    errors += 1
                    continue

                schemas[tuple(sorted(record.keys()))] += 1
                records.append(record)

                topic_counts[topic] += 1
                year_counts[record.get("publication_year")] += 1
                file_count += 1

            except json.JSONDecodeError:
                errors += 1

    if file_count == 0:
        empty_files += 1

if not records:
    raise SystemExit("Analiz edilecek kayıt bulunamadı.")

df = pd.DataFrame(records)

print("\n=== 1. GENEL VERI DURUMU ===")
print("Dosya sayisi:", len(files))
print("Toplam kayit:", len(df))
print("Bos dosya:", empty_files)
print("Hatali JSON kaydi:", errors)
print("Farkli veri semasi:", len(schemas))

print("\n=== 2. VERI SUTUNLARI ===")
print(df.columns.tolist())

print("\n=== 3. DUPLICATE ANALIZI ===")

for col in ["id", "doi"]:
    if col in df.columns:
        valid = df[col].dropna()
        valid = valid[valid.astype(str).str.strip() != ""]

        unique = valid.nunique()
        duplicate = len(valid) - unique

        print(f"\n{col}:")
        print("Dolu kayit:", len(valid))
        print("Benzersiz:", unique)
        print("Tekrar eden:", duplicate)

        if len(valid):
            print(f"Duplicate orani: %{duplicate / len(valid) * 100:.2f}")

print("\n=== 4. EKSIK VERI ANALIZI ===")

def is_missing(value):
    if isinstance(value, (str, list, dict)):
        return len(value.strip()) == 0 if isinstance(value, str) else len(value) == 0
    return bool(pd.isna(value))

missing = df.apply(lambda col: col.map(is_missing)).mean() * 100
print(missing.sort_values(ascending=False).round(2).to_string())

print("\n=== 5. KONU DAGILIMI ===")

topics = pd.Series(topic_counts)

print(topics.describe().round(2))
print("\nEn fazla kayda sahip 5 konu:")
print(topics.nlargest(5))
print("\nEn az kayda sahip 5 konu:")
print(topics.nsmallest(5))

print("\n=== 6. YIL DAGILIMI ===")
print(pd.Series(year_counts).to_string())

print("\n=== 7. ATIF ANALIZI ===")

if "cited_by_count" in df.columns:
    citations = pd.to_numeric(df["cited_by_count"], errors="coerce")
    print(citations.describe().round(2))
    print("Atif almamis makale kaydi:", (citations == 0).sum())

print("\n=== 8. VERI SEMASI ===")

for schema, count in schemas.most_common(5):
    print(f"Kayit sayisi: {count}")
    print("Alanlar:", schema)

print("\n=== ANALIZ TAMAMLANDI ===")
print("\n=== DETAYLI ATIF ANALIZI ===")

s = df["counts_by_year"]

print("Null kayit:", s.isna().sum())
print("Bos liste:", s.map(lambda x: x == []).sum())
print("Dolu liste:", s.map(
    lambda x: isinstance(x, list) and len(x) > 0
).sum())

df["total_citations"] = s.map(
    lambda x: sum(i["cited_by_count"] for i in x)
    if isinstance(x, list) else None
)

print("\nAtif istatistikleri:")
print(df["total_citations"].describe())

print("\nYayin yilina gore ortalama atif:")
print(df.groupby("publication_year")["total_citations"].mean())

print("\n=== MAKALE TUR DAGILIMI ===")
print(df["type"].value_counts())

print("\n=== GERI CEKILEN MAKALELER ===")
print(df["is_retracted"].value_counts())

print("\n=== KONU-YIL DAGILIMI ===")
print(pd.crosstab(
    df["primary_topic"].map(
        lambda x: x.get("id") if isinstance(x, dict) else x
    ),
    df["publication_year"]
))