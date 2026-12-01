"""ResearchRadar | OpenAlex Keyword model veri kumesi (V3).

Kurulum: src/ingestion/keyword_dataset_v3_400.py
Calistirma: .\\.venv\\Scripts\\python.exe -m src.ingestion.keyword_dataset_v3_400

2016-2025 article|preprint yayin sayilari icin 401 hedef Keyword
(40 kucuk hacimli + 3x120 buyuk hacimli + prompt-engineering).

Katalogdaki works_count'a gore secim HEDEFLIDIR, tum Keyword evrenini
istatistiksel olarak temsil ETMEZ. Atif ve model tahmini URETMEZ.
Mevcut V1/V2 ve V5/V6 dosyalarini DEGiSTiRMEZ.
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
DATA_DIR = ROOT / "data" / "samples"
CANDIDATES_FILE = DATA_DIR / "keyword_candidates_v3_400.csv"
COUNTS_FILE = DATA_DIR / "keyword_year_counts_v3_400.csv"
V2_FILE = DATA_DIR / "keyword_pilot_v2_stratified_2016_2025.csv"
V1_FILE = DATA_DIR / "keyword_pilot_2016_2025.csv"
YEARS = tuple(range(2016, 2026))
SEED = 20261129
BANDS = [
    ("100-999", 100, 999, 40),
    ("1000-9999", 1000, 9999, 120),
    ("10000-49999", 10000, 49999, 120),
    ("50000+", 50000, None, 120),
]
META_COLS = ["keyword_id", "keyword_name", "catalog_works_count", "sampling_band"]
COUNT_COLS = META_COLS + ["year", "publication_count", "source", "publication_types"]


def slug(value):
    value = str(value or "").strip().rstrip("/").split("/")[-1]
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value):
        raise ValueError(f"Gecersiz Keyword ID: {value!r}")
    return value


def atomic_save(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def load_saved(path: Path, columns: list[str]):
    if not path.exists():
        return pd.DataFrame(columns=columns)
    df = pd.read_csv(path, dtype={"keyword_id": str})
    if not set(columns).issubset(df.columns):
        raise ValueError(f"Kolon uyusmazligi; mevcut dosya korunuyor: {path}")
    return df[columns].copy()


def validate_counts(df: pd.DataFrame, label: str):
    if df.empty:
        return
    if df.duplicated(["keyword_id", "year"]).any():
        raise ValueError(f"{label}: tekrar eden keyword-yil kaydi var")
    if df["publication_count"].isna().any():
        raise ValueError(f"{label}: eksik yayin sayisi var")
    if (pd.to_numeric(df["publication_count"]) < 0).any():
        raise ValueError(f"{label}: negatif yayin sayisi var")
    if not df["year"].astype(int).isin(YEARS).all():
        raise ValueError(f"{label}: beklenmedik yil var")


def complete_ids(df: pd.DataFrame):
    if df.empty:
        return set()
    groups = df.groupby("keyword_id")
    return {
        k for k, g in groups
        if len(g) == len(YEARS) and set(g["year"].astype(int)) == set(YEARS)
        and g["publication_types"].eq("article|preprint").all()
    }


def reuse_previous_count_frames():
    cached = {}
    for path in (V2_FILE, V1_FILE):
        if not path.exists():
            continue
        prev = pd.read_csv(path, dtype={"keyword_id": str})
        needed = {"keyword_id", "year", "publication_count", "publication_types"}
        if not needed.issubset(prev.columns):
            continue
        validate_counts(prev, str(path))
        for ident in complete_ids(prev):
            if ident not in cached:
                rows = prev[prev["keyword_id"] == ident]
                cached[ident] = dict(zip(
                    rows["year"].astype(int), rows["publication_count"].astype(int)
                ))
    return cached


def make_candidates(session, max_attempts):
    # Onceki pilot Keywordlerini secime dahil ediyoruz: API istegini tekrar etmiyoruz.
    chosen = [{
        "keyword_id": "prompt-engineering", "keyword_name": "Prompt Engineering",
        "catalog_works_count": -1, "sampling_band": "anchor"
    }]
    used = {"prompt-engineering"}
    if V2_FILE.exists():
        prev = pd.read_csv(V2_FILE, dtype={"keyword_id": str})
        required = set(META_COLS)
        if not required.issubset(prev.columns):
            raise ValueError("V2 meta alanlari uyusmuyor")
        for _, row in prev.drop_duplicates("keyword_id").iterrows():
            ident = slug(row["keyword_id"])
            if ident in used:
                continue
            band = str(row["sampling_band"])
            if band not in {b[0] for b in BANDS}:
                continue
            chosen.append({
                "keyword_id": ident,
                "keyword_name": str(row["keyword_name"]),
                "catalog_works_count": int(row["catalog_works_count"]),
                "sampling_band": band
            })
            used.add(ident)

    for band_idx, (band, low, high, quota) in enumerate(BANDS):
        current = sum(x["sampling_band"] == band for x in chosen)
        for attempt in range(max_attempts):
            if current >= quota:
                break
            sample = api_get(session, "/keywords", {
                "filter": f"works_count:>{low - 1}",
                "sample": 100,
                "seed": SEED + 1000 * band_idx + attempt,
                "per_page": 100,
                "select": "id,display_name,works_count",
            })
            for item in sample.get("results") or []:
                ident = slug(item.get("id"))
                name = str(item.get("display_name") or "").strip()
                count = int(item.get("works_count") or 0)
                if not name or ident in used or count < low:
                    continue
                if high is not None and count > high:
                    continue
                chosen.append({
                    "keyword_id": ident, "keyword_name": name,
                    "catalog_works_count": count, "sampling_band": band
                })
                used.add(ident)
                current += 1
                if current >= quota:
                    break
            if current < quota:
                time.sleep(0.1)
        print(f"{band} adaylari: {current} / {quota}", flush=True)
        if current < quota:
            print("UYARI: Bu hacim bandinda hedef dolmadi; eksik sayi uydurulmadi.")

    result = pd.DataFrame(chosen, columns=META_COLS)
    if result["keyword_id"].duplicated().any():
        raise ValueError("Aday seciminde tekrar var")
    atomic_save(result, CANDIDATES_FILE)
    return result


def publication_counts(session, keyword_id):
    response = api_get(session, "/works", {
        "filter": (
            f"keywords.id:{keyword_id},publication_year:2016-2025,"
            "type:article|preprint"
        ),
        "group_by": "publication_year",
        "per_page": 100,
    })
    result = {year: 0 for year in YEARS}
    for item in response.get("group_by") or []:
        y = int(item["key"])
        if y in result:
            result[y] = int(item["count"])
    total = int((response.get("meta") or {}).get("count") or 0)
    if sum(result.values()) != total:
        raise ValueError(f"{keyword_id}: OpenAlex yil toplami meta.count ile uyusmuyor")
    return result


def save_counts_frame(existing, meta, counts, source):
    ident = meta["keyword_id"]
    # Eski kismi ancak yeni 10 yillik blok hazirsa degistir.
    records = [{
        **{k: meta[k] for k in META_COLS},
        "year": year, "publication_count": counts[year],
        "source": source, "publication_types": "article|preprint"
    } for year in YEARS]
    block = pd.DataFrame(records, columns=COUNT_COLS)
    updated = pd.concat([
        existing.loc[existing["keyword_id"] != ident], block
    ], ignore_index=True)
    updated = updated.sort_values(["keyword_id", "year"])
    validate_counts(updated, "V3")
    atomic_save(updated, COUNTS_FILE)
    return updated


def summary(df, candidates):
    valid = complete_ids(df)
    if not valid:
        return
    completed = df[df["keyword_id"].isin(valid)].copy()
    matrix = completed.pivot(index="keyword_id", columns="year", values="publication_count")
    qualifies = matrix.loc[:, 2021:2025].ge(20).sum(axis=1).ge(3)
    print("\n=== V3 VERI SETI OZETI ===")
    print("Aday Keyword:", len(candidates))
    print("10 yillik serisi tamamlanan:", len(valid))
    print("On yeterlilik (>=(3 yil x 20 yayin)):", int(qualifies.sum()))
    print("2025 yayin medyani:", round(matrix[2025].median(), 2))
    merged = candidates.set_index("keyword_id")
    for band in ["anchor", *[x[0] for x in BANDS]]:
        idx = matrix.index.intersection(merged.index[merged["sampling_band"] == band])
        if len(idx):
            print(f"{band}: tamamlanan={len(idx)}, on_uygun={int(qualifies.loc[idx].sum())}")
    print("NOT: Katalog works_count ile yillik article|preprint sayisi ayni olcek DEGIL.")
    print("NOT: Kucuk Keyword'ler genelleme sinamasi icin tutuluyor.")
    print("NOT: Veri secimi hedefli; butun OpenAlex Keyword'lerini temsil etmez.")
    print("ETIKET/MODEL/ATIF VERISI HENUZ URETILMEDI.")
    print("Mevcut V1/V2/V5/V6, API ve dashboard KORUNDU.")
    print("Aday listesi:", CANDIDATES_FILE)
    print("Yillik sayim:", COUNTS_FILE)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-attempts", type=int, default=25)
    parser.add_argument("--limit", type=int, default=0,
                        help="0=tumu; deney icin ilk N Keyword, resumable")
    args = parser.parse_args()
    if not 1 <= args.max_attempts <= 100 or args.limit < 0:
        parser.error("--max-attempts 1-100 ve --limit >= 0 olmali")
    print("=== RESEARCHRADAR KEYWORD DATASET V3 ===", flush=True)
    if CANDIDATES_FILE.exists():
        candidates = load_saved(CANDIDATES_FILE, META_COLS)
        if candidates["keyword_id"].duplicated().any():
            raise ValueError("Kayitli aday listesinde yinelenen keyword var")
        print("Sabit aday listesi kullaniliyor:", len(candidates), flush=True)
    else:
        print("Ilk calistirma: aday listesi olusturuluyor...", flush=True)
        with requests.Session() as session:
            candidates = make_candidates(session, args.max_attempts)
    counts = load_saved(COUNTS_FILE, COUNT_COLS)
    validate_counts(counts, "Kayitli V3")
    already = complete_ids(counts)
    cache = reuse_previous_count_frames()
    selected = candidates.head(args.limit) if args.limit else candidates
    print(f"Islenecek: {len(selected)} | Onceden tamamlanan: {len(already)}", flush=True)
    requests_made = 0
    reused = 0
    with requests.Session() as session:
        for idx, (_, meta) in enumerate(selected.iterrows(), 1):
            item = meta.to_dict()
            ident = item["keyword_id"]
            if ident in already:
                continue
            if ident in cache:
                historical = cache[ident]
                source = "reused_v1_v2"
                reused += 1
            else:
                historical = publication_counts(session, ident)
                source = "openalex_keywords_id"
                requests_made += 1
            counts = save_counts_frame(counts, item, historical, source)
            already.add(ident)
            print(f"[{idx}/{len(selected)}] {ident}: 2025={historical[2025]}, toplam={sum(historical.values())} [{source}]", flush=True)
            if source == "openalex_keywords_id":
                time.sleep(0.10)
    summary(counts, candidates)
    print(f"Bu calistirmada OpenAlex sayim istegi: {requests_made}; V1/V2 yeniden kullanim: {reused}")


if __name__ == "__main__":
    main()
