"""ResearchRadar / OpenAlex Keyword ML veri pilotu (2026-11).

Kurulum: src/ingestion/keyword_pilot_v1.py
Calistirma (proje kokunde):
    .\\.venv\\Scripts\\python.exe -m src.ingestion.keyword_pilot_v1 --limit 30

* Yalnizca OpenAlex keyword birimini kullanir (primary_topic ile karistirmaz).
* Bilim alanini veya hedef etiketi uydurmaz. Bu, model egitimi DEGILDIR.
* 2016-2025 tam yil yayin sayimi (article|preprint) ve veri uygunluk ozeti.
* Her tamamlanan keyword'den sonra CSV'ye guvenli checkpoint yazar.
* V5/V6 modellerini, FastAPI'yi ve dashboard'u DEGISTIRMEZ.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import pandas as pd
import requests

from src.ingestion.dynamic_topic_research import api_get

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/samples/keyword_pilot_2016_2025.csv"
YEARS = tuple(range(2016, 2026))
SEED = 42
ANCHOR = ("prompt-engineering", "Prompt Engineering")
COLUMNS = ["keyword_id", "keyword_name", "year", "publication_count", "source", "publication_types"]


def _slug(raw: object) -> str:
    result = str(raw or "").rstrip("/").split("/")[-1]
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", result):
        raise ValueError(f"Gecersiz Keyword ID: {result!r}")
    return result


def keyword_candidates(session: requests.Session, limit: int) -> list[tuple[str, str]]:
    # Sabit tohumlu kucuk pilot; genel populasyonu temsil ettigi varsayilmaz.
    result = api_get(session, "/keywords", {
        "filter": "works_count:>100",
        "sample": limit,
        "seed": SEED,
        "per_page": limit,
        "select": "id,display_name,works_count",
    })
    entries = result.get("results") or []
    if not entries:
        raise RuntimeError("OpenAlex /keywords bos sonuc dondurdu.")
    candidates = [(ANCHOR[0], ANCHOR[1])]
    found = {ANCHOR[0]}
    for item in entries:
        slug = _slug(item.get("id"))
        name = str(item.get("display_name") or "").strip()
        if not name or slug in found:
            continue
        candidates.append((slug, name))
        found.add(slug)
    return candidates


def yearly_counts(session: requests.Session, slug: str) -> dict[int, int]:
    response = api_get(session, "/works", {
        "filter": (
            f"keywords.id:{slug},publication_year:2016-2025,"
            "type:article|preprint"
        ),
        "group_by": "publication_year",
        "per_page": 100,
    })
    counts = dict.fromkeys(YEARS, 0)
    for item in response.get("group_by") or []:
        year = int(item["key"])
        if year in counts:
            counts[year] = int(item["count"])
    if sum(counts.values()) != int((response.get("meta") or {}).get("count") or 0):
        raise RuntimeError(f"{slug}: OpenAlex yillik toplam uyusmazligi.")
    return counts


def load_previous() -> pd.DataFrame:
    if not OUTPUT.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(OUTPUT, dtype={"keyword_id": str, "keyword_name": str})
    if not set(COLUMNS).issubset(df.columns):
        raise ValueError(f"{OUTPUT}: beklenmeyen eski CSV yapisi; dosyaya dokunulmadi.")
    if df.duplicated(["keyword_id", "year"]).any():
        raise ValueError("CSV'de keyword-yil tekrari var; dosyaya dokunulmadi.")
    if not set(df["year"].dropna().astype(int)).issubset(YEARS):
        raise ValueError("CSV'de 2016-2025 disinda yil var.")
    if not df["publication_types"].eq("article|preprint").all():
        raise ValueError("CSV'de farkli yayin tipi filtreleri var; birlestirilmedi.")
    return df[COLUMNS]


def save_checkpoint(df: pd.DataFrame) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_name(OUTPUT.name + ".tmp")
    df = df.sort_values(["keyword_id", "year"]).reset_index(drop=True)
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(OUTPUT)


def summary(df: pd.DataFrame) -> None:
    df = df.copy()
    df["year"] = pd.to_numeric(df["year"], errors="raise").astype(int)
    df["publication_count"] = pd.to_numeric(df["publication_count"], errors="raise").astype(int)
    groups = df.groupby("keyword_id")
    complete = groups.filter(lambda g: set(g["year"]) == set(YEARS) and len(g) == len(YEARS))
    n = complete["keyword_id"].nunique()
    print("\n=== KEYWORD PILOT OZETI ===")
    print("Tam 2016-2025 dizisi olan keyword:", n)
    if not n:
        return
    subset = complete.pivot(index="keyword_id", columns="year", values="publication_count")
    active = subset.gt(0).sum(axis=1)
    # Ilk modelin 2020-2024 ozelliklerinden 2021-2025 hedefi cikarabilmesi
    # icin en az 2017..2025 sayimlari gerekir. Bu yalnizca kapsam denetimidir.
    enough_history = subset.loc[:, 2017:2025].ge(0).all(axis=1)
    enough_volume = subset.loc[:, 2021:2025].ge(20).sum(axis=1).ge(3)
    print("En az 4 aktif yil:", int(active.ge(4).sum()), "/", n)
    print("2021-2025'te en az 3 yil >=20 yayin:", int(enough_volume.sum()), "/", n)
    print("2017-2025 sayimlari eksiksiz:", int(enough_history.sum()), "/", n)
    print("2025 yayin medyani:", float(subset[2025].median()))
    print("Model EGITILMEDI; tahmin/Recall/Macro-F1 hesaplanmadi.")
    print("Onemli: Anahtar kelimeler farkli alanlarda ve birbiriyle ortuserek gorulebilir.")
    print("Etiket tanimi ve konu/alan gruplamasi daha sonra belirlenecek.")
    print("Kayit:", OUTPUT)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    if not 5 <= args.limit <= 100:
        parser.error("--limit 5..100 arasinda olmali.")

    previous = load_previous()
    completed = {
        slug for slug, group in previous.groupby("keyword_id")
        if set(group["year"].astype(int)) == set(YEARS) and len(group) == len(YEARS)
    }
    print("\n=== RESEARCHRADAR KEYWORD VERI PILOTU ===")
    print("Keyword limiti:", args.limit, "+ Prompt Engineering sabit ornegi")
    print("OpenAlex API istekleri kullanilir; mevcut modeller korunur.")
    with requests.Session() as session:
        candidates = keyword_candidates(session, args.limit)
        print("Secilen benzersiz keyword:", len(candidates))
        current = previous.copy()
        for index, (slug, name) in enumerate(candidates, start=1):
            if slug in completed:
                print(f"[{index}/{len(candidates)}] ONBELLEK {slug}")
                continue
            counts = yearly_counts(session, slug)
            # Eksik/yarim eski keyword satirlari yerine tek tam dizi yazar.
            current = current[current["keyword_id"] != slug]
            new_rows = pd.DataFrame([
                {
                    "keyword_id": slug,
                    "keyword_name": name,
                    "year": year,
                    "publication_count": counts[year],
                    "source": "openalex_keywords_id",
                    "publication_types": "article|preprint",
                }
                for year in YEARS
            ])
            current = pd.concat([current, new_rows], ignore_index=True)
            save_checkpoint(current)
            completed.add(slug)
            print(f"[{index}/{len(candidates)}] {slug}: 2025={counts[2025]}, 2016-2025={sum(counts.values())}")
            time.sleep(0.15)
    summary(current)
    print("V5/V6, API ve Streamlit DEGISTIRILMEDI.")


if __name__ == "__main__":
    main()
