import pandas as pd

from src.api.repository import fetch_all
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SAMPLES = ROOT / "data" / "samples"
PROCESSED = ROOT / "data" / "processed"


TESTS = [
    (
        "topics",
        SAMPLES / "topic_candidates_1500.csv",
        ["topic_id"],
        None
    ),
    (
        "topic_year_counts",
        SAMPLES / "topic_year_counts_1500.csv",
        ["topic_id", "year"],
        None
    ),
    (
        "topic_year_features",
        PROCESSED / "topic_year_features_v4_1500_citations.csv",
        ["topic_id", "year"],
        None
    ),
    (
        "topic_year_citations",
        PROCESSED / "topic_year_citations_v6_1500.csv",
        ["topic_id", "year"],
        None
    ),
    (
        "topic_predictions_v6",
        PROCESSED / "v6_experts_2026_with2024_candidate.csv",
        ["topic_id", "year"],
        "prediction_year = 2026"
    ),
    (
        "keywords",
        SAMPLES / "keyword_candidates_v3_400.csv",
        ["keyword_id"],
        None
    ),
    (
        "keyword_year_counts",
        SAMPLES / "keyword_year_counts_v3_400.csv",
        ["keyword_id", "year"],
        None
    ),
    (
        "keyword_year_features",
        PROCESSED / "keyword_citation_features_v7.csv",
        ["keyword_id", "year"],
        "year < 2025"
    ),
    (
        "keyword_year_features",
        PROCESSED / "keyword_citation_features_v7_2025.csv",
        ["keyword_id", "year"],
        "year = 2025"
    ),
    (
        "keyword_predictions_v7",
        PROCESSED / "keyword_v7_predictions_2026.csv",
        ["keyword_id", "feature_year", "prediction_year"],
        "prediction_year = 2026"
    ),
    (
        "keyword_predictions_v8",
        PROCESSED / "v8_final" / "active_predictions_2026.csv",
        ["keyword_id", "year"],
        "prediction_year = 2026"
    ),
]


def normalize_column(series, column):

    if column == "retrieved_at_utc":
        return pd.to_datetime(series, utc=True)

    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    return series


def compare_dataset(table, csv_path, keys, condition):

    csv_df = pd.read_csv(
        csv_path,
        encoding="utf-8-sig"
    )

    query = f"SELECT * FROM public.{table}"

    if condition:
        query += f" WHERE {condition}"

    db_df = pd.DataFrame(fetch_all(query))

    if db_df.empty:
        raise ValueError("Veritabani sonucu bos.")

    # SQL tablosunda ve CSV'de ortak bulunan sutunlar
    columns = [
        column
        for column in csv_df.columns
        if column in db_df.columns
    ]

    csv_df = csv_df[columns].copy()
    db_df = db_df[columns].copy()

    # Anahtarlara gore sirala
    csv_df = csv_df.sort_values(keys).reset_index(drop=True)
    db_df = db_df.sort_values(keys).reset_index(drop=True)

    # Veri tiplerini karsilastirmaya uygun hale getir
    for column in columns:

        csv_df[column] = normalize_column(
            csv_df[column], column
        )

        db_df[column] = normalize_column(
            db_df[column], column
        )

    # Kayitlari ve degerleri karsilastir
    pd.testing.assert_frame_equal(
        csv_df,
        db_df,
        check_dtype=False,
        check_exact=False,
        rtol=1e-9,
        atol=1e-10
    )

    print(
        f"[OK] {csv_path.name}: "
        f"{len(csv_df)} kayit, "
        f"{len(columns)} sutun"
    )


def main():

    print("=== CSV - POSTGRESQL DOGRULAMA ===\n")

    passed = 0
    failed = 0

    for table, path, keys, condition in TESTS:

        try:

            compare_dataset(
                table,
                path,
                keys,
                condition
            )

            passed += 1

        except Exception as error:

            failed += 1

            print(f"\n[HATA] {path.name}")
            print(error)
            print()

    print("\n=== TEST SONUCLARI ===")

    print("Basarili test:", passed)
    print("Basarisiz test:", failed)
    print("Toplam test:", len(TESTS))

    if failed == 0:
        print("\nTum veri karsilastirmalari basarili!")
    else:
        print("\nIncelenmesi gereken farklar var.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()