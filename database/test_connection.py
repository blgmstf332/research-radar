import psycopg
import getpass

password = getpass.getpass("PostgreSQL sifresi: ")

with psycopg.connect(
    host="localhost",
    port=5432,
    dbname="researchradar",
    user="postgres",
    password=password
) as connection:

    with connection.cursor() as cursor:

        cursor.execute("SELECT current_database();")
        database_name = cursor.fetchone()[0]

        print("PostgreSQL baglantisi basarili!")
        print("Veritabani:", database_name)

        cursor.execute("SELECT COUNT(*) FROM public.topics;")
        topic_count = cursor.fetchone()[0]

        print("Mevcut Topic sayisi:", topic_count)