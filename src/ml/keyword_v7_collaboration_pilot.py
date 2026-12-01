r"""ResearchRadar V7: small, resumable author/institution signal experiment.

Install: src/ml/keyword_v7_collaboration_pilot.py
First:   .\.venv\Scripts\python.exe -m src.ml.keyword_v7_collaboration_pilot --limit 6
Then:    .\.venv\Scripts\python.exe -m src.ml.keyword_v7_collaboration_pilot

Selects 24 Keyword IDs in each of 3 volume bands (72 total), based solely
on feature eligibility in 2019 AND 2020, not on any future label. Samples
up to 80 works per Keyword and publication year 2018..2023. Feature year t
uses ONLY works published <= t. A cached sample contains OpenAlex IDs, not
human names. Runs an apples-to-apples rolling comparison on 2021..2023.

No OpenAlex request or alterations to V5/V6, main V7 data, API or dashboard
apart from creation of NEW files under data/raw and data/processed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, fbeta_score, precision_score, recall_score

from src.ingestion.dynamic_topic_research import api_get
from src.ingestion.keyword_citations_collect_v7 import get_eligible_rows
from src.ml.keyword_ml_pilot_v1 import FEATURES as PUBLICATION_FEATURES, read_source, fit_model
from src.ml.keyword_v7_citations_compare import (
    CITATION_FEATURES, ALL_FEATURES as PUB_CITE_FEATURES,
    build_dataset,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "keyword_collaboration_v7_pilot" / "sample_80"
MANIFEST = BASE / "keyword_v7_collaboration_pilot_ids.csv"
FEATURE_CSV = BASE / "keyword_v7_collaboration_pilot_features.csv"
METRIC_CSV = BASE / "keyword_v7_collaboration_pilot_metrics.csv"
SAMPLE_SIZE = 80
SELECTION_PER_BAND = 24
YEARS = range(2018, 2024)  # last cohort 2023; no 2024/2025 needed for evaluation
BANDS = ("1000-9999", "10000-49999", "50000+")
METHOD = "v7_collaboration_24perband_sample80_year2018to2023_v1"
FEATURES = [
    "authors_per_sampled_work",
    "institutions_per_sampled_work",
    "distinct_authors_per_10_works",
    "distinct_institutions_per_10_works",
    "authors_not_seen_in_prev_sample_share",
    "institutions_not_seen_in_prev_sample_share",
]
ALL = PUB_CITE_FEATURES + FEATURES
META = ["keyword_id", "keyword_name", "sampling_band", "year", "sampled_works",
        "previous_sampled_works", "known_author_works", "known_institution_works",
        "truncated_authorship_works", "source_method"]
FEATURE_COLUMNS = META + FEATURES


def atomic_save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(path)


def atomic_save_csv(path: Path, df: pd.DataFrame, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df[columns].to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def digest(text: str) -> str:
    return hashlib.sha256((METHOD + "|" + text).encode("utf-8")).hexdigest()


def seed(keyword_id: str, year: int) -> int:
    return int(digest(keyword_id + "|" + str(year))[:8], 16) % 2_000_000_000 + 1


def select_keywords() -> pd.DataFrame:
    eligible = get_eligible_rows()  # NO target labels, only year t and earlier pubs
    early = eligible[eligible["year"].isin([2019, 2020])].copy()
    early_ids = early.groupby("keyword_id")["year"].nunique()
    allowed = set(early_ids[early_ids == 2].index)
    choices = early[early["keyword_id"].isin(allowed)][
        ["keyword_id", "keyword_name", "sampling_band"]
    ].drop_duplicates("keyword_id")
    selected: dict[str, pd.DataFrame] = {}
    for band in BANDS:
        group = choices.loc[choices["sampling_band"] == band].copy()
        if len(group) < SELECTION_PER_BAND:
            raise RuntimeError(f"{band}: hedef 24 Keyword, uygun {len(group)}. Orneklem azaltma gerekebilir.")
        group["order"] = group["keyword_id"].map(digest)
        selected[band] = group.sort_values("order").head(SELECTION_PER_BAND).reset_index(drop=True)
    # Interleave bands, so --limit 6 exercises all three volume bands.
    rows = []
    for index in range(SELECTION_PER_BAND):
        for band in BANDS:
            row = selected[band].iloc[index]
            rows.append({"keyword_id": str(row["keyword_id"]),
                         "keyword_name": str(row["keyword_name"]),
                         "sampling_band": str(band),
                         "selection_method": METHOD})
    planned = pd.DataFrame(rows)
    if MANIFEST.exists():
        old = pd.read_csv(MANIFEST, dtype={"keyword_id": str}, encoding="utf-8-sig")
        if not {"keyword_id", "keyword_name", "sampling_band", "selection_method"}.issubset(old.columns):
            raise ValueError("Pilot secim listesi eksik kolonlar iceriyor.")
        if not old["selection_method"].eq(METHOD).all():
            raise ValueError("Var olan pilot secim listesinin yontemi farkli.")
        if old["keyword_id"].tolist() != planned["keyword_id"].tolist():
            raise ValueError("Pilot secim listesi degismis; ham orneklem korunarak durduruldu.")
        return old
    atomic_save_csv(MANIFEST, planned, ["keyword_id", "keyword_name", "sampling_band", "selection_method"])
    return planned


def short_id(value: object, prefix: str) -> str | None:
    if not isinstance(value, str):
        return None
    val = value.strip().rstrip("/").rsplit("/", 1)[-1]
    if val.startswith(prefix) and val[len(prefix):].isdigit():
        return val
    return None


def transform_works(raw: list[dict], year: int) -> list[dict]:
    if not isinstance(raw, list) or len(raw) > SAMPLE_SIZE:
        raise ValueError("OpenAlex orneklem buyuklugu uyumsuz")
    converted = []
    seen_work = set()
    for work in raw:
        wid = short_id(work.get("id"), "W")
        if not wid or wid in seen_work:
            raise ValueError("Makalede eksik/tekrarlanan OpenAlex work ID")
        seen_work.add(wid)
        if int(work.get("publication_year") or -1) != year:
            raise ValueError(f"{wid}: yanlis publication_year")
        if work.get("type") not in ("article", "preprint"):
            raise ValueError(f"{wid}: farkli yayin turu")
        authorships = work.get("authorships")
        if not isinstance(authorships, list):
            raise ValueError(f"{wid}: authorships alanini API donmedi")
        author_ids = set()
        institution_ids = set()
        for auth in authorships:
            ident = short_id((auth.get("author") or {}).get("id"), "A")
            if ident:
                author_ids.add(ident)
            for ins in auth.get("institutions") or []:
                iid = short_id((ins or {}).get("id"), "I")
                if iid:
                    institution_ids.add(iid)
        converted.append({"id": wid, "authors": sorted(author_ids),
                          "institutions": sorted(institution_ids),
                          "truncated": bool(work.get("is_authors_truncated", False))})
    if converted and not any(w["authors"] for w in converted):
        raise ValueError("Orneklemde hic yazar kimligi yok; API semasi kontrol edilmeli.")
    return converted


def validate_cached(works: list[dict]) -> None:
    if not isinstance(works, list) or len(works) > SAMPLE_SIZE:
        raise ValueError("Bozuk cache work listesi")
    ids = [w.get("id") for w in works]
    if len(ids) != len(set(ids)) or not all(short_id(w, "W") for w in ids):
        raise ValueError("Cache work ID bozuk")
    for w in works:
        if not isinstance(w.get("authors"), list) or not isinstance(w.get("institutions"), list):
            raise ValueError("Cache author/institution listesi bozuk")
        if not all(short_id(x, "A") for x in w["authors"]):
            raise ValueError("Cache author IDs bozuk")
        if not all(short_id(x, "I") for x in w["institutions"]):
            raise ValueError("Cache institution IDs bozuk")


def load_sample(session: requests.Session, keyword_id: str, year: int,
                known_count: int, counters: dict) -> list[dict]:
    path = RAW / f"{keyword_id}_{year}.json"
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            cache = json.load(stream)
        if (cache.get("method") != METHOD or cache.get("keyword_id") != keyword_id
                or cache.get("year") != year or cache.get("sample_size") != SAMPLE_SIZE):
            raise ValueError(f"Cache yontemi uyusmuyor: {path}")
        validate_cached(cache["works"])
        counters["cache"] += 1
        return cache["works"]
    if known_count == 0:
        works = []
        counters["zero"] += 1
    else:
        response = api_get(session, "/works", {
            "filter": f"keywords.id:{keyword_id},publication_year:{year},type:article|preprint",
            "sample": SAMPLE_SIZE,
            "seed": seed(keyword_id, year),
            "per_page": SAMPLE_SIZE,
            "select": "id,publication_year,type,authorships,is_authors_truncated",
        })
        counters["api"] += 1
        works = transform_works(response.get("results") or [], year)
        if not works:
            raise ValueError(f"{keyword_id} / {year}: gecmiste {known_count} makale vardi, API 0 dondu")
    validate_cached(works)
    atomic_save_json(path, {"method": METHOD, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                            "keyword_id": keyword_id, "year": year,
                            "sample_size": SAMPLE_SIZE, "works": works})
    return works


def cohort_counts(works: list[dict]) -> dict:
    authors, institutions = set(), set()
    author_contributions, inst_contributions = 0, 0
    authored, with_inst, truncated = 0, 0, 0
    for work in works:
        aa = set(work["authors"])
        ii = set(work["institutions"])
        authors.update(aa)
        institutions.update(ii)
        author_contributions += len(aa)
        inst_contributions += len(ii)
        authored += bool(aa)
        with_inst += bool(ii)
        truncated += bool(work["truncated"])
    n = len(works)
    return {"authors": authors, "institutions": institutions, "n": n,
            "authors_per_work": author_contributions / n if n else 0.,
            "inst_per_work": inst_contributions / n if n else 0.,
            "known_author_works": authored, "known_institution_works": with_inst,
            "truncated": truncated}


def make_features(keyword_id: str, name: str, band: str, year: int,
                  previous: list[dict], current: list[dict]) -> dict:
    a, b = cohort_counts(previous), cohort_counts(current)
    return {"keyword_id": keyword_id, "keyword_name": name, "sampling_band": band,
            "year": year, "sampled_works": b["n"], "previous_sampled_works": a["n"],
            "known_author_works": b["known_author_works"],
            "known_institution_works": b["known_institution_works"],
            "truncated_authorship_works": b["truncated"], "source_method": METHOD,
            "authors_per_sampled_work": b["authors_per_work"],
            "institutions_per_sampled_work": b["inst_per_work"],
            "distinct_authors_per_10_works": 10 * len(b["authors"]) / b["n"] if b["n"] else 0.,
            "distinct_institutions_per_10_works": 10 * len(b["institutions"]) / b["n"] if b["n"] else 0.,
            "authors_not_seen_in_prev_sample_share": (
                len(b["authors"] - a["authors"]) / len(b["authors"]) if b["authors"] else 0.),
            "institutions_not_seen_in_prev_sample_share": (
                len(b["institutions"] - a["institutions"]) / len(b["institutions"]) if b["institutions"] else 0.),
            }


def read_saved() -> pd.DataFrame:
    if not FEATURE_CSV.exists():
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    df = pd.read_csv(FEATURE_CSV, dtype={"keyword_id": str}, encoding="utf-8-sig")
    if not set(FEATURE_COLUMNS).issubset(df.columns) or df.duplicated(["keyword_id", "year"]).any():
        raise ValueError("Mevcut pilot features CSV bozuk")
    if not df["source_method"].eq(METHOD).all():
        raise ValueError("Mevcut pilot features CSV farkli metottan")
    return df[FEATURE_COLUMNS].copy()


def collect(ids: pd.DataFrame, limit: int) -> None:
    target = ids.head(limit) if limit else ids
    source = read_source()
    index = source.set_index(["keyword_id", "year"])["publication_count"]
    old = read_saved()
    counts = {"api": 0, "cache": 0, "zero": 0}
    print("=== V7: ARASTIRMACI / KURUM PILOTU ===", flush=True)
    print(f"Secilen Keyword: {len(ids)}, bu sefer: {len(target)}", flush=True)
    print("2018-2023 yayin kohortlari; en fazla 80 rastgele makale / keyword-yil.", flush=True)
    print("Sadece t ve t-1 yayinlarindan t yili ozellikleri uretilir.", flush=True)
    with requests.Session() as session:
        for idx, row in enumerate(target.itertuples(index=False), 1):
            ident = str(row.keyword_id)
            cohorts = {}
            for y in YEARS:
                n = int(index.loc[(ident, y)])
                cohorts[y] = load_sample(session, ident, y, n, counts)
            rows = [make_features(ident, str(row.keyword_name), str(row.sampling_band), t,
                                  cohorts[t - 1], cohorts[t]) for t in range(2019, 2024)]
            df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
            preserved = old.loc[old["keyword_id"] != ident]
            old = df if preserved.empty else pd.concat([preserved, df], ignore_index=True)
            old = old.sort_values(["keyword_id", "year"])
            atomic_save_csv(FEATURE_CSV, old, FEATURE_COLUMNS)
            if idx <= 6 or idx % 10 == 0 or idx == len(target):
                print(f"[{idx}/{len(target)}] {ident}: API={counts['api']} cache={counts['cache']} bos_yil={counts['zero']}", flush=True)
    print(f"Ozellik CSV satiri: {len(old)} | API: {counts['api']} | Cache: {counts['cache']}", flush=True)
    print("Ozellik dosyasi:", FEATURE_CSV, flush=True)


def eval_metrics(year: int, method: str, y: np.ndarray, score: np.ndarray,
                 threshold: float) -> dict:
    predicted = (score >= threshold).astype(int)
    k = min(20, len(score))
    return {"year": year, "method": method, "n": len(score), "positives": int(y.sum()),
            "threshold": threshold, "recall": recall_score(y, predicted, zero_division=0),
            "precision": precision_score(y, predicted, zero_division=0),
            "macro_f1": f1_score(y, predicted, average="macro", zero_division=0),
            "f2": fbeta_score(y, predicted, beta=2, zero_division=0),
            "average_precision": average_precision_score(y, score),
            "precision_at_20": float(y[np.argsort(-score)[:k]].mean()),
            "predicted_positive_rate": float(predicted.mean())}


def evaluate(ids: pd.DataFrame) -> None:
    df = read_saved()
    selected = ids["keyword_id"].tolist()
    expected = pd.MultiIndex.from_product([selected, range(2019, 2024)],
                                          names=["keyword_id", "year"])
    found = pd.MultiIndex.from_frame(df[["keyword_id", "year"]])
    missing = expected.difference(found)
    if len(missing):
        print(f"TUM PILOT TAMAMLANMADI: Eksik {len(missing)} satir. Ornek: {list(missing[:3])}", flush=True)
        return
    if not df["keyword_id"].isin(selected).all():
        raise ValueError("Pilot CSV icerisinde beklenmedik Keyword var")
    df = df[df["keyword_id"].isin(selected)].copy()
    df["year"] = df["year"].astype(int)
    for col in FEATURES + ["sampled_works", "previous_sampled_works"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if not np.isfinite(df[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Kurum/yazar ozelliklerinde NaN veya sonsuzluk var")
    # Comparable rows: all models use exact same selected IDs and years.
    base = build_dataset()
    base = base.loc[(base["year"] <= 2023) & base["keyword_id"].isin(selected)].copy()
    merged = base.merge(df[["keyword_id", "year"] + FEATURES + ["sampled_works"]],
                        on=["keyword_id", "year"], how="left", validate="one_to_one")
    if merged[FEATURES].isna().any().any():
        raise ValueError("Karsilastirmada eksik yazar/kurum ozelligi var")
    if (merged["sampled_works"] <= 0).any():
        raise ValueError("Egitim icin bos makale orneklemi var; once analiz edilmeli")
    ystats = merged.groupby("year")["target_strong_growth"].agg(["size", "sum"])
    print("\n=== ESLESMIS PILOT VERI ===")
    print(ystats.to_string())
    results = []
    for val_year in (2021, 2022, 2023):
        train = merged.loc[merged["year"] < val_year]
        val = merged.loc[merged["year"] == val_year]
        if len(train) < 60 or len(val) < 20 or train["target_strong_growth"].nunique() != 2 or val["target_strong_growth"].nunique() != 2:
            raise ValueError(f"{val_year} orneklem yetersiz. Train={len(train)} Val={len(val)}")
        base_rf = fit_model(train)  # publication only
        cite_rf = clone(base_rf)
        cite_rf.fit(train[PUB_CITE_FEATURES], train["target_strong_growth"].astype(int))
        full_rf = clone(base_rf)
        full_rf.fit(train[ALL], train["target_strong_growth"].astype(int))
        truth = val["target_strong_growth"].astype(int).to_numpy()
        scores = {
            "RF_Yayin": base_rf.predict_proba(val[PUBLICATION_FEATURES])[:, 1],
            "RF_Yayin_Atif": cite_rf.predict_proba(val[PUB_CITE_FEATURES])[:, 1],
            "RF_Yayin_Atif_Kurum": full_rf.predict_proba(val[ALL])[:, 1],
        }
        for name, sc in scores.items():
            for threshold in (0.5, 0.375):
                results.append(eval_metrics(val_year, name, truth, sc, threshold))
        print(f"{val_year}: train={len(train)} val={len(val)} gercek_yukselen={int(truth.sum())}")
    table = pd.DataFrame(results)
    atomic_save_csv(METRIC_CSV, table, list(table.columns))
    print("\n=== ANA KARSILASTIRMA (SABIT 0.50 ESIGI, 2021-2023) ===")
    print(table.loc[table["threshold"] == 0.5, ["year", "method", "n", "recall", "precision", "macro_f1", "average_precision", "precision_at_20"]].round(4).to_string(index=False))
    summary = table.groupby(["method", "threshold"])[["recall", "precision", "macro_f1", "f2", "average_precision", "precision_at_20", "predicted_positive_rate"]].mean()
    print("\n=== ORTALAMALAR: 0.50 ve ONCEDEN SECILEN 0.375 ===")
    print(summary.round(4).to_string())
    print("\nUYARI: Bu 72 Keyword'luk hedefli pilot. Onceki 401 Keyword skorlarina dogrudan esitlenemez.")
    print("UYARI: 0.375 esigi daha once 2021-2023 kullanilarak secildi, bagimsiz test degil.")
    print("UYARI: Birden fazla Keyword ayni makaleyi paylasabilir; OpenAlex yazar/kurum eslestirmeleri bugun revize edilmis olabilir.")
    print("UYARI: 'Not seen in previous sample' gercekten alana yeni katilan kisi/kurum demek DEGIL.")
    print("MODEL KAYDEDILMEDI; V5/V6, API, dashboard, mevcut V7 degismedi.")
    print("Metrikler:", METRIC_CSV)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="0=tum 72 Keyword, 6=kisa API testi")
    parser.add_argument("--evaluate-only", action="store_true", help="OpenAlex cagirmadan var olan pilotu degerlendir")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit negatif olamaz")
    ids = select_keywords()
    if args.evaluate_only:
        evaluate(ids)
    else:
        collect(ids, args.limit)
        if args.limit == 0:
            evaluate(ids)
        else:
            print("Kisa test tamamlandi. Sorunsuzsa --limit olmadan calistir.")


if __name__ == "__main__":
    main()
