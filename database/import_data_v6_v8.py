import csv
import getpass
import math
from decimal import Decimal
from datetime import datetime
from pathlib import Path

import psycopg
from psycopg import sql


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
PROCESSED = ROOT / "data" / "processed"


# Tablo, CSV dosyasi, birincil anahtar, ek alanlar
DATASETS = [
    (
        "topics",
        SAMPLES / "topic_candidates_1500.csv",
        ["topic_id"],
        {}
    ),
    (
        "topic_year_counts",
        SAMPLES / "topic_year_counts_1500.csv",
        ["topic_id", "year"],
        {}
    ),
    (
        "topic_year_features",
        PROCESSED / "topic_year_features_v4_1500_citations.csv",
        ["topic_id", "year"],
        {}
    ),
    (
        "topic_year_citations",
        PROCESSED / "topic_year_citations_v6_1500.csv",
        ["topic_id", "year"],
        {}
    ),
    (
        "topic_predictions_v6",
        PROCESSED / "v6_experts_2026_with2024_candidate.csv",
        ["topic_id", "year", "prediction_year"],
        {"prediction_year": 2026}
    ),
    (
        "keywords",
        SAMPLES / "keyword_candidates_v3_400.csv",
        ["keyword_id"],
        {}
    ),
    (
        "keyword_year_counts",
        SAMPLES / "keyword_year_counts_v3_400.csv",
        ["keyword_id", "year"],
        {}
    ),
    (
        "keyword_year_features",
        PROCESSED / "keyword_citation_features_v7.csv",
        ["keyword_id", "year"],
        {}
    ),
    (
        "keyword_year_features",
        PROCESSED / "keyword_citation_features_v7_2025.csv",
        ["keyword_id", "year"],
        {
            "citation_retracted_excluded": None,
            "citation_missing_history": None
        }
    ),
    (
        "keyword_predictions_v7",
        PROCESSED / "keyword_v7_predictions_2026.csv",
        ["keyword_id", "feature_year", "prediction_year"],
        {}
    ),
    (
        "keyword_predictions_v8",
        PROCESSED / "v8_final" / "active_predictions_2026.csv",
        ["keyword_id", "year", "prediction_year"],
        {"prediction_year": 2026}
    ),
]


EXPECTED_COUNTS = {
    "topics": 1500,
    "topic_year_counts": 15000,
    "topic_year_features": 15000,
    "topic_year_citations": 10500,
    "topic_predictions_v6": 1500,
    "keywords": 401,
    "keyword_year_counts": 4010,
    "keyword_year_features": 2322,
    "keyword_predictions_v7": 335,
    "keyword_predictions_v8": 335,
}


# CSV'de bulunup SQL tablosunda tekrar tutulmayan alanlar
ALLOWED_EXTRA_COLUMNS = {
    "topic_year_counts": {
        "topic_name", "domain", "field", "subfield"
    },
    "keyword_year_counts": {
        "keyword_name", "catalog_works_count", "sampling_band"
    },
}


# 1. CSV degerlerini SQL veri tiplerine donustur
def convert_value(value, data_type):

    if value is None:
        return None

    value = str(value).strip()

    if value == "":
        return None

    if data_type in ("smallint", "integer", "bigint"):
        number = Decimal(value)

        if not number.is_finite():
            raise ValueError(f"Gecersiz sayi: {value}")

        if number != number.to_integral_value():
            raise ValueError(f"Tam sayi bekleniyor: {value}")

        return int(number)

    if data_type in ("double precision", "real", "numeric"):
        number = float(value)

        if not math.isfinite(number):
            raise ValueError(f"Gecersiz sayisal deger: {value}")

        return number

    if data_type == "boolean":

        if value.lower() in ("true", "1"):
            return True

        if value.lower() in ("false", "0"):
            return False

        raise ValueError(f"Gecersiz boolean: {value}")

    if data_type == "timestamp with time zone":
        return datetime.fromisoformat(
            value.replace("Z", "+00:00")
        )

    return value


# 2. PostgreSQL tablosunun sutunlarini ve veri tiplerini al
def get_table_columns(connection, table):

    with connection.cursor() as cursor:

        cursor.execute(
            """
            SELECT column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = %s
            ORDER BY ordinal_position
            """,
            (table,)
        )

        columns = dict(cursor.fetchall())

    if not columns:
        raise ValueError(f"Tablo bulunamadi: {table}")

    return columns


# 3. CSV dosyasini oku ve dogrula
def read_dataset(connection, table, file_path,
                 key_columns, extra_values):

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dosya bulunamadi: {file_path}"
        )

    table_columns = get_table_columns(connection, table)

    rows = []
    seen_keys = set()

    with file_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        csv_columns = set(reader.fieldnames or [])

        available_columns = csv_columns | set(extra_values)

        missing = set(table_columns) - available_columns

        if missing:
            raise ValueError(
                f"{file_path.name} eksik sutunlar: {missing}"
            )

        unexpected = (
            csv_columns
            - set(table_columns)
            - ALLOWED_EXTRA_COLUMNS.get(table, set())
        )

        if unexpected:
            raise ValueError(
                f"{file_path.name} beklenmeyen sutunlar: "
                f"{unexpected}"
            )

        columns = list(table_columns)

        for line_number, row in enumerate(reader, start=2):

            row.update(extra_values)

            try:
                converted = {
                    column: convert_value(
                        row[column],
                        table_columns[column]
                    )
                    for column in columns
                }

                key = tuple(
                    converted[column]
                    for column in key_columns
                )

                if None in key:
                    raise ValueError("Bos anahtar")

                if key in seen_keys:
                    raise ValueError(
                        f"Tekrarli anahtar: {key}"
                    )

                seen_keys.add(key)

                rows.append(
                    tuple(
                        converted[column]
                        for column in columns
                    )
                )

            except Exception as error:

                raise ValueError(
                    f"{file_path.name}, "
                    f"satir {line_number}: {error}"
                ) from error

    if not rows:
        raise ValueError(f"Bos CSV dosyasi: {file_path.name}")

    print(
        f"CSV kontrol edildi: "
        f"{file_path.name} -> {len(rows)} kayit"
    )

    return columns, rows, seen_keys


# 4. UPSERT sorgusunu olustur
def create_upsert_query(table, columns, key_columns):

    column_names = sql.SQL(", ").join(
        sql.Identifier(column)
        for column in columns
    )

    placeholders = sql.SQL(", ").join(
        sql.Placeholder()
        for _ in columns
    )

    conflict_columns = sql.SQL(", ").join(
        sql.Identifier(column)
        for column in key_columns
    )

    updates = sql.SQL(", ").join(
        sql.SQL("{} = EXCLUDED.{}").format(
            sql.Identifier(column),
            sql.Identifier(column)
        )
        for column in columns
        if column not in key_columns
    )

    return sql.SQL(
        """
        INSERT INTO {} ({})
        VALUES ({})
        ON CONFLICT ({})
        DO UPDATE SET {}
        """
    ).format(
        sql.Identifier("public", table),
        column_names,
        placeholders,
        conflict_columns,
        updates
    )


# 5. Eski V5 yayin sayilarini koru
def archive_v5_counts(connection):

    with connection.cursor() as cursor:

        cursor.execute(
            "CREATE SCHEMA IF NOT EXISTS legacy_v5"
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS
                legacy_v5.topic_year_counts AS
            SELECT *
            FROM public.topic_year_counts
            """
        )

        cursor.execute(
            """
            SELECT COUNT(*)
            FROM legacy_v5.topic_year_counts
            """
        )

        count = cursor.fetchone()[0]

        if count != 5000:
            raise ValueError(
                f"V5 arsivinde beklenmeyen kayit sayisi: {count}"
            )

        print(f"V5 yayin arsivi: {count} kayit")


# 6. Aktarim sonrasi kayit sayilarini kontrol et
def validate_database(connection):

    print("\n--- VERITABANI KONTROLLERI ---")

    with connection.cursor() as cursor:

        for table, expected in EXPECTED_COUNTS.items():

            query = sql.SQL(
                "SELECT COUNT(*) FROM {}"
            ).format(
                sql.Identifier("public", table)
            )

            cursor.execute(query)

            actual = cursor.fetchone()[0]

            print(
                f"{table}: {actual} / {expected}"
            )

            if actual != expected:
                raise ValueError(
                    f"{table} kayit sayisi uyusmuyor."
                )


# 7. Ana program
def main():

    print("ResearchRadar V6/V8 veri aktarimi\n")

    password = getpass.getpass(
        "PostgreSQL sifresi: "
    )

    with psycopg.connect(
        host="localhost",
        port=5432,
        dbname="researchradar",
        user="postgres",
        password=password
    ) as connection:

        print("\nPostgreSQL baglantisi basarili!\n")

        prepared_data = []
        table_keys = {}

        # Once tum CSV dosyalarini kontrol et
        for table, path, keys, extra in DATASETS:

            columns, rows, seen = read_dataset(
                connection,
                table,
                path,
                keys,
                extra
            )

            previous_keys = table_keys.setdefault(
                table, set()
            )

            if previous_keys.intersection(seen):
                raise ValueError(
                    f"Dosyalar arasi tekrarli anahtar: {table}"
                )

            previous_keys.update(seen)

            prepared_data.append(
                (table, columns, keys, rows)
            )

        for table, expected in EXPECTED_COUNTS.items():

            if len(table_keys[table]) != expected:
                raise ValueError(
                    f"CSV kayit sayisi uyusmuyor: {table}"
                )

        print("\nTum CSV dosyalari dogrulandi.")

        # Eski yayin verilerini guncellemeden once koru
        archive_v5_counts(connection)

        print("\n--- VERI AKTARIMI BASLADI ---")

        # Verileri iliski sirasina gore aktar
        for table, columns, keys, rows in prepared_data:

            query = create_upsert_query(
                table,
                columns,
                keys
            )

            with connection.cursor() as cursor:

                cursor.executemany(query, rows)

            print(
                f"Aktarildi: {table} -> {len(rows)} kayit"
            )

        validate_database(connection)

    print("\nTum veriler basariyla aktarildi!")
    print("PostgreSQL transaction tamamlandi.")


if __name__ == "__main__":
    main()