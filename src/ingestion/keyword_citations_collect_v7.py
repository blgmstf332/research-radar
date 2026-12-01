"""ResearchRadar V7 — Keyword-specific citation features (historical cohort sampling).

Place in: src/ingestion/keyword_citations_collect_v7.py
Run, short audit: .\\.venv\\Scripts\\python.exe -m src.ingestion.keyword_citations_collect_v7 --limit 8
Run, all:         .\\.venv\\Scripts\\python.exe -m src.ingestion.keyword_citations_collect_v7

Reads existing Keyword 2016-2025 series, samples ONLY publication-year (t-1)
article|preprint works for a feature at year t (2019-2024). A work's citations
in years t-1 and t are used. Later citations are NEVER part of the features.

Creates exclusively:
  data/raw/keyword_citations_v7/sample_80/{keyword_id}_{publication_year}.json
  data/processed/keyword_citation_features_v7.csv

Caches each request atomically. Resuming is safe, even after Ctrl+C. Does NOT
train or modify V5/V6, API, dashboard or the existing Keyword dataset.

Caveat: counts_by_year was queried today; retrospective OpenAlex index changes
can alter historic counts. This limits how pristine historical backtesting is.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.ingestion.dynamic_topic_research import api_get
from src.ml.keyword_ml_pilot_v1 import (
    FEATURES as PUBLICATION_FEATURES,
    MIN_PUBLICATIONS,
    features_and_targets,
    read_source,
)

ROOT = Path(__file__).resolve().parents[2]
YEARS = tuple(range(2019, 2025))
SAMPLE_N = 80
RAW_DIR = ROOT / "data" / "raw" / "keyword_citations_v7" / f"sample_{SAMPLE_N}"
OUTPUT = ROOT / "data" / "processed" / "keyword_citation_features_v7.csv"
METHOD_VERSION = "v7_keyword_tminus1_cohort_article_preprint_80_v1"
FIELDS = [
    "keyword_id", "keyword_name", "sampling_band", "year", "publication_count",
    "citation_sample_size", "citation_velocity_1y",
    "citation_velocity_median", "early_citation_mean",
    "citation_works_sampled", "citation_retracted_excluded",
    "citation_missing_history", "citation_source_method",
]


def atomic_json_save(payload: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))
    temporary.replace(path)


def atomic_csv_save(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    df.to_csv(temporary, index=False, encoding="utf-8-sig", columns=FIELDS)
    temporary.replace(path)


def get_eligible_rows():
    source = read_source()
    enriched = features_and_targets(source)
    # Eligibility depends ONLY on current/past publications and current/past
    # publication features, never on future outcomes or validation labels.
    eligible = enriched.loc[
        enriched["year"].isin(YEARS)
        & enriched["publication_count"].ge(MIN_PUBLICATIONS)
        & enriched[PUBLICATION_FEATURES].notna().all(axis=1),
        ["keyword_id", "keyword_name", "sampling_band", "year", "publication_count"],
    ].copy()
    if eligible.duplicated(["keyword_id", "year"]).any():
        raise ValueError("Tekrarlanan Keyword-yil girdileri var.")
    source_idx = source.set_index(["keyword_id", "year"])["publication_count"]
    eligible["previous_year_publications"] = [
        int(source_idx.loc[(str(row.keyword_id), int(row.year) - 1)])
        for row in eligible.itertuples(index=False)
    ]
    return eligible.sort_values(["keyword_id", "year"]).reset_index(drop=True)


def stable_seed(keyword_id: str, publication_year: int) -> int:
    digest = hashlib.sha256(f"{METHOD_VERSION}|{keyword_id}|{publication_year}".encode()).digest()
    return 1 + int.from_bytes(digest[:4], "big") % 2_000_000_000


def validate_works(works: list[dict], pub_year: int):
    if not isinstance(works, list) or len(works) > SAMPLE_N:
        raise ValueError(f"{pub_year}: gecersiz orneklem buyuklugu")
    ids = set()
    for work in works:
        ident = work.get("id")
        if not isinstance(ident, str) or not ident or ident in ids:
            raise ValueError(f"{pub_year}: bos/tekrarlanan eser ID")
        ids.add(ident)
        if int(work.get("publication_year") or -1) != pub_year:
            raise ValueError(f"{pub_year}: farkli yayin yili")
        if work.get("type") not in ("article", "preprint"):
            raise ValueError(f"{pub_year}: makale / preprint harici kayit")
        history = work.get("counts_by_year")
        if history is not None and not isinstance(history, list):
            raise ValueError(f"{pub_year}: gecersiz counts_by_year")
        if history is not None:
            seen_years = set()
            for entry in history:
                y = int(entry["year"])
                count = int(entry["cited_by_count"])
                if count < 0 or y in seen_years:
                    raise ValueError(f"{pub_year}: atif yili tekrari/negatif sayim")
                seen_years.add(y)


def load_or_fetch(session: requests.Session, keyword_id: str, pub_year: int,
                  previous_count: int, counters: dict):
    filename = f"{keyword_id}_{pub_year}.json"
    path = RAW_DIR / filename
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        if (payload.get("method_version") != METHOD_VERSION or
                payload.get("keyword_id") != keyword_id or
                int(payload.get("publication_year") or 0) != pub_year or
                int(payload.get("sample_size") or 0) != SAMPLE_N):
            raise ValueError(f"Orneklem uyumsuz; dosya otomatik silinmedi: {path}")
        works = payload.get("works")
        validate_works(works, pub_year)
        counters["cache"] += 1
        return works

    if previous_count == 0:
        works = []
        counters["zero_cohorts"] += 1
    else:
        response = api_get(session, "/works", {
            "filter": (
                f"keywords.id:{keyword_id},publication_year:{pub_year},"
                "type:article|preprint"
            ),
            "sample": SAMPLE_N,
            "seed": stable_seed(keyword_id, pub_year),
            "per_page": SAMPLE_N,
            "select": "id,publication_year,type,counts_by_year,is_retracted",
        })
        works = response.get("results") or []
        counters["api"] += 1
        if not works:
            # An empty response can be legitimate after OpenAlex revisions,
            # but don't mask suspicious zeroes when historical data has records.
            print(f"  UYARI: {keyword_id}/{pub_year}: gecmiste {previous_count} yayin, API ornegi 0", flush=True)
    validate_works(works, pub_year)
    atomic_json_save({
        "method_version": METHOD_VERSION,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "keyword_id": keyword_id,
        "publication_year": pub_year,
        "sample_size": SAMPLE_N,
        "works": works,
    }, path)
    return works


def citation_metrics(works: list[dict], pub_year: int):
    """Only citations in publication year and the *immediately following* year.

    Feature year t=pub_year+1. No later citation can flow into this feature.
    Equivalent meaning to V6's citation velocity/early citation features.
    """
    next_citations = []
    early_citations = []
    no_history = 0
    retracted = 0
    for work in works:
        if work.get("is_retracted") is True:
            retracted += 1
            continue
        history = work.get("counts_by_year")
        if history is None:
            no_history += 1
            continue
        annual = {int(x["year"]): int(x["cited_by_count"]) for x in history}
        own_year = annual.get(pub_year, 0)
        next_year = annual.get(pub_year + 1, 0)
        next_citations.append(next_year)
        early_citations.append(own_year + next_year)

    usable = len(next_citations)
    return {
        "citation_sample_size": usable,
        "citation_velocity_1y": statistics.mean(next_citations) if usable else math.nan,
        "citation_velocity_median": statistics.median(next_citations) if usable else math.nan,
        "early_citation_mean": statistics.mean(early_citations) if usable else math.nan,
        "citation_works_sampled": len(works),
        "citation_retracted_excluded": retracted,
        "citation_missing_history": no_history,
        "citation_source_method": METHOD_VERSION,
    }


def read_existing():
    if not OUTPUT.exists():
        return pd.DataFrame(columns=FIELDS)
    old = pd.read_csv(OUTPUT, dtype={"keyword_id": str})
    if set(old.columns) != set(FIELDS):
        raise ValueError(f"Mevcut V7 atif CSV kolonlari uyusmuyor: {OUTPUT}")
    if old.duplicated(["keyword_id", "year"]).any():
        raise ValueError("Kaydedilmis V7 atif dosyasinda tekrarlanan satir var")
    if not old["citation_source_method"].eq(METHOD_VERSION).all():
        raise ValueError("Atif ozelliklerinin yontem surumu degismis; dosya korunuyor")
    return old[FIELDS]


def main():
    parser = argparse.ArgumentParser(description="OpenAlex V7 Keyword atif orneklemleri")
    parser.add_argument("--limit", type=int, default=0,
                        help="0=tum uygun Keyword'ler; 8=kisa API/cache testi")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit 0 veya daha buyuk olmali")

    eligible = get_eligible_rows()
    ids = sorted(eligible["keyword_id"].unique())
    if args.limit:
        ids = ids[:args.limit]
    work = eligible[eligible["keyword_id"].isin(ids)].copy()
    existing = read_existing()
    counters = {"api": 0, "cache": 0, "zero_cohorts": 0, "completed": 0}
    print("=== V7 KEYWORD: TARIHSEL ATIF OZELLIKLERI TOPLAMA ===", flush=True)
    print(f"Toplam uygun keyword/yil: {len(eligible)}; islenecek keyword/yil: {len(work)}", flush=True)
    print(f"Islenecek Keyword sayisi: {len(ids)}", flush=True)
    print("Orneklem: her uygun feature yilinda, bir ONCEKI yilin en cok 80 makalesi", flush=True)
    print("Kisit: yalnizca publication_year t-1 ve atif yillari t-1 ile t", flush=True)

    with requests.Session() as session:
        for idx, ident in enumerate(ids, start=1):
            batch = work[work["keyword_id"] == ident]
            rows = []
            for row in batch.itertuples(index=False):
                t = int(row.year)
                prev = int(row.previous_year_publications)
                works = load_or_fetch(session, ident, t - 1, prev, counters)
                metrics = citation_metrics(works, t - 1)
                rows.append({
                    "keyword_id": ident,
                    "keyword_name": str(row.keyword_name),
                    "sampling_band": str(row.sampling_band),
                    "year": t,
                    "publication_count": int(row.publication_count),
                    **metrics,
                })
            if rows:
                new = pd.DataFrame(rows, columns=FIELDS)
                updated = pd.concat([
                    existing[~((existing["keyword_id"] == ident) &
                               (existing["year"].astype(int).isin(new["year"])))],
                    new,
                ], ignore_index=True)
                updated = updated.sort_values(["keyword_id", "year"])
                atomic_csv_save(updated, OUTPUT)
                existing = updated
            counters["completed"] += 1
            if idx <= 5 or idx % 10 == 0 or idx == len(ids):
                print(f"[{idx}/{len(ids)}] {ident}: yillar={len(batch)} "
                      f"API={counters['api']} cache={counters['cache']} "
                      f"bos_cohort={counters['zero_cohorts']}", flush=True)

    saved = read_existing()
    n_good = int(saved["citation_sample_size"].gt(0).sum()) if not saved.empty else 0
    print("\n=== V7 ATIF TOPLAMA OZETI ===", flush=True)
    print("CSV satiri:", len(saved), flush=True)
    print("Atif ornegi bulunan satir:", n_good, flush=True)
    print("Bu calistirmada OpenAlex istek sayisi:", counters["api"], flush=True)
    print("Bu calistirmada onbellek kullanimi:", counters["cache"], flush=True)
    print("Yeni dosya:", OUTPUT, flush=True)
    print("Ham orneklem klasoru:", RAW_DIR, flush=True)
    print("NOT: Her yil icin yalnizca o yil sonuna kadarki atiflar hesaplandi.", flush=True)
    print("NOT: OpenAlex geriye donuk indeks duzeltmeleri tamamen giderilemez.", flush=True)
    print("NOT: Atif orneklemi tam evren degildir; model henuz EGITILMEDI.", flush=True)
    print("V5/V6, API, dashboard, Keyword temel CSV degismedi.", flush=True)


if __name__ == "__main__":
    main()
