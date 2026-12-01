"""ResearchRadar | OpenAlex keyword hacim katmanli ikinci veri pilotu.

Proje kokunde kurulum:
    src/ingestion/keyword_pilot_v2_stratified.py

Calistirma:
    .\\.venv\\Scripts\\python.exe -m src.ingestion.keyword_pilot_v2_stratified --per-band 8

Amac: OpenAlex /keywords katalog works_count'a gore dort hacim diliminden
aday secip, 2016-2025 yil bazinda article|preprint yayinlarini saymak.
Bu bir model EGITIMI degildir. V1 dosyasi dahil mevcut dosyalara dokunmaz.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

from src.ingestion.dynamic_topic_research import api_get

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data/samples/keyword_pilot_v2_stratified_2016_2025.csv"
V1_FILE = ROOT / "data/samples/keyword_pilot_2016_2025.csv"
YEARS = tuple(range(2016, 2026))
ANCHOR = ("prompt-engineering", "Prompt Engineering")
SEED = 20261129
BANDS = [
    ("100-999", 100, 999),
    ("1000-9999", 1000, 9999),
    ("10000-49999", 10000, 49999),
    ("50000+", 50000, None),
]
COLUMNS = [
    "keyword_id", "keyword_name", "catalog_works_count", "sampling_band",
    "year", "publication_count", "source", "publication_types"
]


def slug_from_id(value: object) -> str:
    slug = str(value or "").rstrip("/").split("/")[-1]
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug):
        raise ValueError(f"Gecersiz keyword kimligi: {value!r}")
    return slug


def select_candidates(session: requests.Session, per_band: int):
    """Katalog works_count dilimlerinde hedefli ornekleme (temsili degildir)."""
    chosen = [(ANCHOR[0], ANCHOR[1], -1, "anchor")]
    used = {ANCHOR[0]}

    for idx, (band, low, high) in enumerate(BANDS):
        group = []
        # Tek alt sinir filtresi + yerel ust sinir: API'de tekrarlanan filtrelere bagimli degiliz.
        # 100 kayitlik denemeler; 3 farkli seed ile yetmezse eksigi bildiririz.
        for attempt in range(3):
            amount = min(100, max(per_band * 8, 40))
            result = api_get(session, "/keywords", {
                "filter": f"works_count:>{low - 1}",
                "sample": amount,
                "seed": SEED + idx * 100 + attempt,
                "per_page": amount,
                "select": "id,display_name,works_count",
            })
            for kw in result.get("results") or []:
                name = str(kw.get("display_name") or "").strip()
                if not name:
                    continue
                ident = slug_from_id(kw.get("id"))
                count = int(kw.get("works_count") or 0)
                if count < low or (high is not None and count > high):
                    continue
                if ident in used or any(item[0] == ident for item in group):
                    continue
                group.append((ident, name, count, band))
                if len(group) >= per_band:
                    break
            if len(group) >= per_band:
                break
        chosen.extend(group)
        used.update(row[0] for row in group)
        print(f"Aday grubu {band}: {len(group)} / {per_band}", flush=True)
        if len(group) < per_band:
            print("  NOT: Bu grupta ornekleme kotasi dolmadi; eksik sayi uydurulmadi.")
    return chosen


def publication_counts(session: requests.Session, keyword_id: str):
    payload = api_get(session, "/works", {
        "filter": (
            f"keywords.id:{keyword_id},"
            "publication_year:2016-2025,"
            "type:article|preprint"
        ),
        "group_by": "publication_year",
        "per_page": 100,
    })
    count_by_year = {year: 0 for year in YEARS}
    for item in payload.get("group_by") or []:
        year = int(item["key"])
        if year in count_by_year:
            count_by_year[year] = int(item["count"])
    total = int((payload.get("meta") or {}).get("count") or 0)
    if sum(count_by_year.values()) != total:
        raise ValueError(f"{keyword_id}: yillik yayin toplami uyusmuyor")
    return count_by_year


def load_checkpoint() -> pd.DataFrame:
    if not OUTPUT.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(OUTPUT, dtype={"keyword_id": str, "keyword_name": str})
    if not set(COLUMNS).issubset(df.columns):
        raise ValueError("V2 CSV yapisi farkli; guvenlik icin islem durdu")
    if df.duplicated(["keyword_id", "year"]).any():
        raise ValueError("V2 CSV dosyasinda yinelenen keyword/yil var")
    return df[COLUMNS]


def v1_counts_for(keyword_id: str):
    """Birinci pilotta sayilan keyword icin gereksiz API istegini onler."""
    if not V1_FILE.exists():
        return None
    # V1 dosyasi kucuk; her seferinde okuyabiliriz.
    v1 = pd.read_csv(V1_FILE, dtype={"keyword_id": str})
    v1 = v1[v1["keyword_id"] == keyword_id]
    if len(v1) != len(YEARS) or set(v1["year"].astype(int)) != set(YEARS):
        return None
    if not v1["publication_types"].eq("article|preprint").all():
        return None
    return dict(zip(v1["year"].astype(int), v1["publication_count"].astype(int)))


def save(df: pd.DataFrame):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUTPUT.with_name(OUTPUT.name + ".tmp")
    df.sort_values(["keyword_id", "year"]).to_csv(
        temp, index=False, encoding="utf-8-sig"
    )
    temp.replace(OUTPUT)


def summarize(df: pd.DataFrame):
    if df.empty:
        return
    df = df.copy()
    df["year"] = df["year"].astype(int)
    df["publication_count"] = df["publication_count"].astype(int)
    complete = df.groupby("keyword_id").filter(
        lambda g: len(g) == len(YEARS) and set(g["year"]) == set(YEARS)
    )
    per_year = complete.pivot(index="keyword_id", columns="year", values="publication_count")
    meta = complete.drop_duplicates("keyword_id").set_index("keyword_id")
    usable = per_year.loc[:, 2021:2025].ge(20).sum(axis=1).ge(3)
    print("\n=== STRATIFIED KEYWORD PILOT OZETI ===")
    print("Tam 10 yillik seri:", len(per_year))
    print("2021-2025 arasinda en az 3 yil >=20 yayin:", int(usable.sum()))
    for band in ["anchor", *[x[0] for x in BANDS]]:
        ids = meta.index[meta["sampling_band"] == band]
        if not len(ids):
            continue
        counts = per_year.loc[ids]
        print(
            f"{band}: keyword={len(ids)}, 2025 medyan yayin={counts[2025].median():.1f}, "
            f"on uygunluk={int(usable.loc[ids].sum())}/{len(ids)}"
        )
    print("UYARI: works_count tum katalogu kapsar; sayilan veri sadece 2016-2025 article|preprint'tir.")
    print("UYARI: Bu hedefli hacim pilotu tum Keyword evrenini temsil etmez.")
    print("ETIKET VE MODEL HENUZ OLUSTURULMADI.")
    print("V1 ve V5/V6 dosyalari, API ve dashboard DEGISTIRILMEDI.")
    print("Kayit:", OUTPUT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-band", type=int, default=8)
    args = parser.parse_args()
    if args.per_band < 3 or args.per_band > 12:
        parser.error("--per-band 3 ile 12 arasinda olmali")
    print("=== KEYWORD HACIM KATMANLI PILOT V2 ===", flush=True)
    existing = load_checkpoint()
    complete_ids = {
        ident for ident, g in existing.groupby("keyword_id")
        if len(g) == len(YEARS) and set(g["year"].astype(int)) == set(YEARS)
    }
    with requests.Session() as session:
        choices = select_candidates(session, args.per_band)
        print("Toplam benzersiz aday:", len(choices), flush=True)
        for i, (keyword_id, name, works_count, band) in enumerate(choices, 1):
            if keyword_id in complete_ids:
                print(f"[{i}/{len(choices)}] ONBELLEK {keyword_id}", flush=True)
                continue
            historical = v1_counts_for(keyword_id)
            reused = historical is not None
            if historical is None:
                historical = publication_counts(session, keyword_id)
            existing = existing[existing["keyword_id"] != keyword_id]
            rows = pd.DataFrame([
                {
                    "keyword_id": keyword_id, "keyword_name": name,
                    "catalog_works_count": works_count, "sampling_band": band,
                    "year": year, "publication_count": historical[year],
                    "source": "openalex_keywords_id", "publication_types": "article|preprint",
                }
                for year in YEARS
            ])
            existing = pd.concat([existing, rows], ignore_index=True)
            save(existing)
            marker = " (V1 sayimi kullanildi)" if reused else ""
            print(f"[{i}/{len(choices)}] {keyword_id}: 2025={historical[2025]}, 2016-2025={sum(historical.values())}{marker}", flush=True)
            if not reused:
                time.sleep(0.15)
    summarize(existing)


if __name__ == "__main__":
    main()
