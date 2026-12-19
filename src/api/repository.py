from src.api.database import get_connection


def fetch_all(query, params=None):

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(query, params)

            return cursor.fetchall()


def fetch_one(query, params=None):

    with get_connection() as connection:

        with connection.cursor() as cursor:

            cursor.execute(query, params)

            return cursor.fetchone()


def get_topics():

    return fetch_all("""
        SELECT
            topic_id,
            topic_name,
            domain,
            field,
            subfield,
            works_count
        FROM public.topics
        ORDER BY topic_id
    """)


def get_topic_year_counts(topic_id):

    return fetch_all("""
        SELECT
            year,
            publication_count
        FROM public.topic_year_counts
        WHERE topic_id = %s
        ORDER BY year
    """, (topic_id.upper(),))


def get_topic_scores(year, limit):

    return fetch_all("""
        SELECT
            s.topic_id,
            t.topic_name,
            t.domain,
            s.year,
            s.growth_1y_pct,
            s.citation_velocity_1y,
            s.research_emergence_score
        FROM public.topic_year_scores AS s
        JOIN public.topics AS t
            ON s.topic_id = t.topic_id
        WHERE s.year = %s
          AND s.research_emergence_score IS NOT NULL
          AND s.research_emergence_score
              NOT IN (
                  'NaN'::double precision,
                  'Infinity'::double precision,
                  '-Infinity'::double precision
              )
        ORDER BY
            s.research_emergence_score DESC,
            s.topic_id
        LIMIT %s
    """, (year, limit))


if __name__ == "__main__":

    topics = get_topics()

    print("Toplam Topic:", len(topics))

    print("\nIlk Topic:")
    print(topics[0])

    print("\nYillik yayin verileri:")
    print(get_topic_year_counts(topics[0]["topic_id"]))

    print("\n2025 skorlarindan ilk 3 kayit:")
    print(get_topic_scores(2025, 3))