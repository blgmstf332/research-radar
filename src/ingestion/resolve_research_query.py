r"""ResearchRadar: OpenAlex topic / keyword / title resolver (read-only).

Copy to: src/ingestion/resolve_research_query.py
From ResearchRadar root run:
    .\.venv\Scripts\python.exe -m src.ingestion.resolve_research_query --query "prompt engineering"

Uses the project's existing OpenAlex API client, including its API key.
Does not modify the dashboard, models, or any CSV. Does not claim that
keyword/title searches are directly compatible with V6 primary-topic models.
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from dataclasses import dataclass

import requests

from src.ingestion.dynamic_topic_research import (
    YEARS,
    api_get,
    load_local_topic,
    local_year_counts,
)


@dataclass(frozen=True)
class Resolution:
    query: str
    matched_name: str
    mode: str  # local_topic, openalex_topic, openalex_keyword, title_search
    entity_id: str | None
    candidates: list[tuple[str, str]]


def canonical(value: object) -> str:
    """Conservative spelling normalization: never silently translate topics."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    text = text.replace("ı", "i")
    return " ".join(re.findall(r"\w+", text, flags=re.UNICODE))


# Function words ignored when a long query is turned into search terms.
# Domain words ("detection", "images") are kept: they narrow the search.
STOPWORDS = {
    "a", "an", "and", "or", "the", "for", "in", "on", "of", "to", "with", "by",
    "as", "from", "at", "into", "via", "using", "based", "its", "their", "is",
    "are", "be", "this", "that", "these", "those", "towards", "toward",
    "through", "ve", "veya", "ile", "icin", "bir", "bu",
}
# Queries with at least this many key terms are searched as terms in
# title+abstract instead of as an exact title phrase (which returns ~0 hits).
LONG_QUERY_MIN_TERMS = 4
TITLE_PHRASE = "title_exact_phrase"
TITLE_ABSTRACT_TERMS = "title_abstract_all_terms"


def key_terms(query: str) -> list[str]:
    """Meaningful, de-duplicated terms of a query, in their original order."""
    tokens = canonical(query).split()
    return list(dict.fromkeys(t for t in tokens if t not in STOPWORDS and len(t) > 1))


def title_search_scope(query: str) -> str:
    return TITLE_ABSTRACT_TERMS if len(key_terms(query)) >= LONG_QUERY_MIN_TERMS else TITLE_PHRASE


def clean_entity_id(raw: object, expected_prefix: str) -> str:
    text = str(raw or "").strip().rstrip("/")
    if not text:
        return ""
    item = text.split("/")[-1]
    if expected_prefix == "T":
        return item.upper() if re.fullmatch(r"(?i)t\d+", item) else ""
    # Keyword IDs are lowercase ASCII slugs in OpenAlex.
    return item if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", item) else ""


def exact_record(records: list[dict], query: str) -> dict | None:
    target = canonical(query)
    return next(
        (record for record in records
         if canonical(record.get("display_name")) == target),
        None,
    )


def resolve(session: requests.Session, query: str) -> Resolution:
    local = load_local_topic(query)
    if local:
        return Resolution(
            query=query,
            matched_name=str(local.get("topic_name") or query),
            mode="local_topic",
            entity_id=clean_entity_id(local.get("topic_id"), "T"),
            candidates=[],
        )

    topics = api_get(session, "/topics", {"search": query, "per_page": 10}).get("results") or []
    topic_exact = exact_record(topics, query)
    if topic_exact:
        topic_id = clean_entity_id(topic_exact.get("id"), "T")
        if topic_id:
            return Resolution(
                query=query,
                matched_name=str(topic_exact.get("display_name") or query),
                mode="openalex_topic",
                entity_id=topic_id,
                candidates=[],
            )

    # Do not treat a semantically related but broader topic as an exact match.
    topic_candidates = [
        (clean_entity_id(t.get("id"), "T"), str(t.get("display_name") or ""))
        for t in topics[:5]
    ]
    topic_candidates = [(i, n) for i, n in topic_candidates if i and n]

    keywords = api_get(session, "/keywords", {"search": query, "per_page": 10}).get("results") or []
    keyword_exact = exact_record(keywords, query)
    if keyword_exact:
        slug = clean_entity_id(keyword_exact.get("id"), "keyword")
        if slug:
            return Resolution(
                query=query,
                matched_name=str(keyword_exact.get("display_name") or query),
                mode="openalex_keyword",
                entity_id=slug,
                candidates=topic_candidates,
            )

    return Resolution(
        query=query,
        matched_name=query,
        mode="title_search",
        entity_id=None,
        candidates=topic_candidates,
    )


def fetch_counts(session: requests.Session, found: Resolution) -> dict[int, int]:
    if found.mode == "local_topic":
        if not found.entity_id:
            raise ValueError("Yerel kayit icin konu kimligi gecersiz.")
        local = local_year_counts(found.entity_id)
        return {year: int(local.get(year, 0)) for year in YEARS}

    filters = "publication_year:2016-2025,type:article|preprint"
    params = {"filter": filters, "group_by": "publication_year", "per_page": 100}

    if found.mode == "openalex_topic":
        params["filter"] += f",primary_topic.id:{found.entity_id}"
    elif found.mode == "openalex_keyword":
        params["filter"] += f",keywords.id:{found.entity_id}"
    elif title_search_scope(found.query) == TITLE_ABSTRACT_TERMS:
        # Long titles/descriptions: every key term must occur (stemmed) in the
        # title or abstract. An exact quoted phrase of 10+ words matches ~nothing.
        params["filter"] += ",title_and_abstract.search:" + " ".join(key_terms(found.query))
    else:
        q = found.query.strip()
        params["search.title"] = f'"{q}"' if len(q.split()) > 1 else q

    data = api_get(session, "/works", params)
    counts = {year: 0 for year in YEARS}
    for entry in data.get("group_by") or []:
        year = int(entry["key"])
        if year in counts:
            counts[year] = int(entry["count"])

    total = int((data.get("meta") or {}).get("count") or 0)
    if sum(counts.values()) != total:
        raise ValueError(
            f"OpenAlex sayim tutarsiz: yillik toplam {sum(counts.values())}, meta {total}."
        )
    return counts


def print_report(result: Resolution, counts: dict[int, int]) -> None:
    print("\n=== RESEARCHRADAR KONU COZUMLENMESI ===")
    print("Sorgu:", result.query)
    print("Eslesen:", result.matched_name)
    print("Eslesme turu:", result.mode)
    print("OpenAlex kimligi:", result.entity_id or "Yok")
    if result.candidates:
        print("\nBenzer OpenAlex Topic adaylari (OTOMATIK SECILMEDI):")
        for tid, name in result.candidates:
            print(" -", tid, "|", name)

    print("\nYil  Yayin")
    for year in YEARS:
        print(f"{year}: {counts[year]}")
    total = sum(counts.values())
    print("Toplam:", total)
    active = sum(v > 0 for v in counts.values())
    print("Yayin bulunan yil:", active, "/", len(YEARS))

    if result.mode == "local_topic":
        print("\nSONUC: Kayitli V6 konusu. Mevcut V6 tahmin endpoint'ini kullanin.")
    elif result.mode == "openalex_topic":
        print("\nSONUC: OpenAlex Topic dogrulandi. primary_topic.id kullanildi.")
        print("V6 tahmini henuz YOK: 11 ozellik ayni kurallarla hesaplanmali.")
    elif result.mode == "openalex_keyword":
        print("\nSONUC: OpenAlex Keyword dogrulandi. keywords.id kullanildi.")
        print("Bu kavram V6'nin primary_topic egitim birimiyle AYNI DEGIL.")
        print("Keyword icin dogrudan V6 tahmini uretilmeyecek.")
    else:
        print("\nSONUC: Topic/Keyword birebir eslesmedi; baslik aramasi yapildi.")
        print("Bu yayinlarin kavramsal ilgililigi ayrica dogrulanmali.")

    if total == 0:
        print("UYARI: Yayin bulunamadi; bu, konunun kesinlikle populer olmadigini kanitlamaz.")
    elif total < 100 or active < 4:
        print("UYARI: Tarihsel veri sinirli; yeni gelisen konu da olabilir.")
    print("\nMODELLER, CSV'LER VE API/DASHBOARD DEGISTIRILMEDI.")


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAlex Topic/Keyword cozumleyici")
    parser.add_argument("--query", required=True, help="Aranacak akademik kavram")
    args = parser.parse_args()
    query = args.query.strip()
    if not 2 <= len(query) <= 150:
        parser.error("Konu ifadesi 2-150 karakter olmali.")

    with requests.Session() as session:
        result = resolve(session, query)
        counts = fetch_counts(session, result)
    print_report(result, counts)


if __name__ == "__main__":
    main()
