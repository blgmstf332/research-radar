import os
from pathlib import Path
from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]

load_dotenv(ROOT / ".env")


@contextmanager
def get_connection():

    connection = psycopg.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", "5432")),
        dbname=os.getenv("DB_NAME", "researchradar"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD"),
        row_factory=dict_row,
        connect_timeout=10
    )

    try:
        yield connection

    finally:
        connection.close()


def test_connection():

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(
                "SELECT current_database() AS database_name"
            )

            return cursor.fetchone()


if __name__ == "__main__":
    print(test_connection())