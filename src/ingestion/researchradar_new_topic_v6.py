r"""ResearchRadar V6: run guarded experimental inference for a NEW OpenAlex Topic.

Place this file in: src/ingestion/new_topic_v6.py
Run from project root:
  .\.venv\Scripts\python.exe -m src.ingestion.new_topic_v6 --self-test
  .\.venv\Scripts\python.exe -m src.ingestion.new_topic_v6 --query "<exact OpenAlex Topic name>"
  .\.venv\Scripts\python.exe -m src.ingestion.new_topic_v6 --topic-id T12345

This script never modifies data, models, FastAPI or Streamlit.
Only exact OpenAlex Topics (primary_topic.id) may be scored. Keywords are blocked.
A local citation-parity audit MUST pass before any ML prediction is produced.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import psycopg

from src.api.repository import fetch_all

from src.ingestion.dynamic_topic_research import api_get
from src.ingestion.resolve_research_query import resolve

ROOT = Path(__file__).resolve().parents[2]
RAW_CACHE = ROOT / "data/raw/work_details_v6/sample_100"
V6_FEATURES = ROOT / "data/processed/topic_year_features_v4_1500_citations.csv"
V6_MODEL = ROOT / "models/v6_experts_2026_with2024_candidate.joblib"

FEATURES = [
    "publication_count", "growth_1y_pct", "growth_2y_pct", "growth_3y_pct",
    "growth_acceleration", "growth_stability", "citation_sample_size",
    "citation_velocity_1y", "citation_velocity_median", "early_citation_mean",
    "domain_growth_percentile",
]
CITATION_FEATURES = (
    "citation_sample_size", "citation_velocity_1y",
    "citation_velocity_median", "early_citation_mean",
)


def work_topic_id(work: dict) -> str:
    return str(((work.get("primary_topic") or {}).get("id") or "")).rstrip("/").split("/")[-1].upper()


def citation_features(works: list[dict], topic_id: str, publication_year: int = 2024) -> dict:
    """V6-style next-year citation cohort. Excludes all 2026+ citations."""
    target_id = topic_id.upper()
    ids = set()
    next_cites = []
    early_cites = []

    for w in works:
        work_id = w.get("id")
        if not work_id or work_id in ids:
            raise ValueError("Makale kimligi eksik veya tekrarlanmis.")
        ids.add(work_id)
        if int(w.get("publication_year") or 0) != publication_year:
            raise ValueError("Orneklemde yanlis yayin yili var.")
        if work_topic_id(w) != target_id:
            raise ValueError("Orneklemde baska bir primary_topic var.")
        if w.get("type") not in ("article", "preprint"):
            raise ValueError("Orneklemde baska yayin turu var.")
        if w.get("is_retracted") is True:
            continue

        history = w.get("counts_by_year")
        if history is None:
            # Source may not expose a citation history for this record.
            continue
        if not isinstance(history, list):
            raise ValueError("Gecersiz counts_by_year verisi.")
        year_to_count: dict[int, int] = {}
        for entry in history:
            year = int(entry.get("year") or 0)
            c = int(entry.get("cited_by_count") or 0)
            if c < 0:
                raise ValueError("Negatif atif sayisi.")
            if year in year_to_count:
                raise ValueError("Bir makalede tekrarlanan atif yili.")
            year_to_count[year] = c
        # Publication year + one year is the 2025 feature cutoff.
        next_cites.append(year_to_count.get(publication_year + 1, 0))
        early_cites.append(
            year_to_count.get(publication_year, 0)
            + year_to_count.get(publication_year + 1, 0)
        )

    return {
        "citation_sample_size": len(next_cites),
        "citation_velocity_1y": statistics.mean(next_cites) if next_cites else np.nan,
        "citation_velocity_median": statistics.median(next_cites) if next_cites else np.nan,
        "early_citation_mean": statistics.mean(early_cites) if early_cites else np.nan,
    }


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def reference_citation_features() -> pd.DataFrame:
    """Saved 2025 V6 citation features, indexed by topic_id.

    Since the PostgreSQL migration the API reads them from
    public.topic_year_features (imported from V6_FEATURES); the CSV is used
    only when the database is unreachable.
    """
    try:
        rows = fetch_all("""
            SELECT topic_id, year, citation_sample_size, citation_velocity_1y,
                   citation_velocity_median, early_citation_mean
            FROM public.topic_year_features
            WHERE year = 2025
        """)
        base = pd.DataFrame(rows)
    except psycopg.Error:
        if not V6_FEATURES.exists():
            raise RuntimeError(
                "V6 ozellik tablosu bulunamadi: veritabani erisilemedi ve "
                "data/processed/topic_year_features_v4_1500_citations.csv yok."
            )
        base = pd.read_csv(V6_FEATURES, dtype={"topic_id": str})
    if base.empty:
        raise RuntimeError("V6 referans ozellik tablosu bos.")
    base["topic_id"] = base["topic_id"].astype(str)
    return base[base["year"].eq(2025)].set_index("topic_id")


def parity_check(reference_limit: int = 35) -> None:
    """Fail closed unless citation formulas reproduce *actual* saved V6 rows.

    Inspect only the historical cached 2024 cohorts. No new API requests are made.
    """
    if not RAW_CACHE.is_dir():
        raise RuntimeError(
            "V6 orneklem onbellegi bulunamadi: "
            + RAW_CACHE.relative_to(ROOT).as_posix()
            + " klasoru (git'te yok; eski ResearchRadar klasorunden kopyalanmali)."
        )
    base = reference_citation_features()

    # V6 samples are files for each topic/publication-year, often Txxxxx_2024.jsonl.
    # Discover by BOTH topic ID and publication year in the filename.
    files = []
    for path in RAW_CACHE.rglob("*.jsonl"):
        stem = path.stem
        found_id = re.search(r"(?i)T\d+", stem)
        if found_id and re.search(r"(?<!\d)2024(?!\d)", stem):
            topic = found_id.group(0).upper()
            if topic in base.index:
                files.append((topic, path))
    # Include examples with diverse deterministic positions, not just smallest T IDs.
    files.sort(key=lambda item: item[0])
    if not files:
        raise RuntimeError(
            "2024 orneklem JSONL dosyalari adlarindan bulunamadi. "
            "Lutfen RAW_CACHE altinda 2-3 dosya adini paylasin."
        )
    indices = np.linspace(0, len(files) - 1, min(reference_limit, len(files)), dtype=int)
    tested = 0
    problems = []
    checked = set()
    for idx in indices:
        topic_id, path = files[int(idx)]
        if topic_id in checked:
            continue
        checked.add(topic_id)
        works = read_jsonl(path)
        try:
            actual = citation_features(works, topic_id)
        except ValueError as exc:
            problems.append(f"{topic_id}: invalid cache ({exc})")
            continue
        expected = base.loc[topic_id]
        if isinstance(expected, pd.DataFrame):
            raise RuntimeError(f"V6'da tekrarlanan 2025 konusu: {topic_id}")
        tested += 1
        for f in CITATION_FEATURES:
            a = actual[f]
            b = expected[f]
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) != pd.isna(b) or abs(float(a) - float(b)) > 0.02001:
                problems.append(f"{topic_id} / {f}: yeniden={a}, V6={b}")

    print("=== V6 ATIF PARITESI (2025) ===")
    print("Bulunan 2024 orneklem dosyasi:", len(files))
    print("Karsilastirilan konu:", tested)
    print("Uyumsuz deger:", len(problems))
    for item in problems[:12]:
        print("UYUMSUZ:", item)
    if tested < 8 or problems:
        raise RuntimeError(
            "V6 atif hesaplari kaynak veriyle tam uyumlu degil. "
            "ML tahmini GUVENLIK ICIN ENGELLENDI. Ciktiyi paylasin."
        )
    print("BASARILI: Atif ozellikleri V6 ile 0.02 toleransla uyusuyor.")


def publication_features(counts: dict[int, int]) -> dict:
    years = list(range(2016, 2026))
    df = pd.DataFrame({"year": years, "publication_count": [counts.get(y, 0) for y in years]})
    for lag in (1, 2, 3):
        denominator = df["publication_count"].shift(lag).replace(0, np.nan)
        df[f"growth_{lag}y_pct"] = (
            (df["publication_count"] - df["publication_count"].shift(lag))
            / denominator * 100
        )
    df["growth_acceleration"] = (
        df["growth_1y_pct"] - df["growth_1y_pct"].shift(1)
    )
    df["growth_stability"] = (
        df["growth_1y_pct"].rolling(window=3, min_periods=3).std(ddof=0)
    )
    round_cols = [
        "growth_1y_pct", "growth_2y_pct", "growth_3y_pct",
        "growth_acceleration", "growth_stability",
    ]
    df[round_cols] = df[round_cols].round(2)
    return df.loc[df["year"].eq(2025)].iloc[0].to_dict()


def domain_percentile(domain: str, new_growth: float, topic_id: str) -> float:

    try:
        rows = fetch_all("""
            SELECT
                topic_id,
                domain,
                year,
                growth_1y_pct
            FROM public.topic_year_features
            WHERE year = 2025
            ORDER BY topic_id
        """)

    except psycopg.Error as exc:
        raise RuntimeError(
            "V6 referans ozellikleri veritabanindan alinamadi."
        ) from exc

    if not rows:
        raise RuntimeError(
            "V6 referans ozellik tablosu bos."
        )

    base = pd.DataFrame(rows)
    base = base.loc[base["year"].eq(2025), ["topic_id", "domain", "growth_1y_pct"]].copy()
    if (base["topic_id"] == topic_id).any():
        raise ValueError("Bu konu 1500 kayitli konu arasinda; mevcut V6 tahminini kullanin.")
    peers = base.loc[base["domain"].eq(domain), "growth_1y_pct"]
    if len(peers) < 30:
        raise ValueError(f"V6 alan eslesmesi belirsiz: {domain!r}")
    rank_values = pd.concat([peers.reset_index(drop=True), pd.Series([new_growth])], ignore_index=True)
    rank = rank_values.rank(pct=True, method="average").iloc[-1]
    if not np.isfinite(rank):
        raise ValueError("Alan icindeki buyume siralamasi hesaplanamadi.")
    return float(rank)


def fetch_new_topic_2025(session: requests.Session, topic_id: str) -> tuple[dict, dict]:
    topic_id = topic_id.strip().upper()
    if not re.fullmatch(r"T\d+", topic_id):
        raise ValueError("OpenAlex Topic ID T ve rakamlardan olusmali.")
    topic = api_get(session, f"/topics/{topic_id}", {})
    actual_id = str(topic.get("id") or "").split("/")[-1].upper()
    if actual_id != topic_id:
        raise ValueError("OpenAlex Topic ID uyusmuyor.")
    domain = (topic.get("domain") or {}).get("display_name")
    if not domain:
        raise ValueError("OpenAlex topic.domain mevcut degil.")

    counts_response = api_get(session, "/works", {
        "filter": (
            f"primary_topic.id:{topic_id},publication_year:2016-2025,"
            "type:article|preprint"
        ),
        "group_by": "publication_year", "per_page": 100,
    })
    counts = {year: 0 for year in range(2016, 2026)}
    for entry in counts_response.get("group_by", []):
        y = int(entry["key"])
        if y in counts:
            counts[y] = int(entry["count"])
    total = int((counts_response.get("meta") or {}).get("count") or 0)
    if sum(counts.values()) != total:
        raise ValueError("OpenAlex yillik sayim/meta tutarsiz.")

    # Exactly V6's training cohort for 2025 citation features: 2024 sampled works.
    seed = 42 + int(topic_id[1:]) + 2024
    works_response = api_get(session, "/works", {
        "filter": f"primary_topic.id:{topic_id},publication_year:2024,type:article|preprint",
        "sample": 100, "seed": seed, "per_page": 100,
        "select": "id,publication_year,type,counts_by_year,primary_topic,is_retracted",
    })
    works = works_response.get("results") or []
    if len(works) > 100:
        raise ValueError("Orneklem 100 makaleyi asti.")
    output = publication_features(counts)
    output.update(citation_features(works, topic_id))
    output["domain_growth_percentile"] = domain_percentile(domain, output["growth_1y_pct"], topic_id)
    return topic, {"counts": counts, "sampled_2024": len(works), "features": output, "domain": domain}


def score_topic(topic_id: str) -> None:
    parity_check()
    if not V6_MODEL.is_file():
        raise FileNotFoundError(f"Aktif V6 model paketi yok: {V6_MODEL}")
    with requests.Session() as session:
        topic, info = fetch_new_topic_2025(session, topic_id)

    features = info["features"]
    print("\n=== YENI OPENALEX TOPIC: 2025 OZELLIKLERI ===")
    print("Konu:", topic.get("display_name"))
    print("ID:", topic_id)
    print("Alan:", info["domain"])
    print("2024 yayin:", info["counts"][2024], "| 2025 yayin:", info["counts"][2025])
    print("2024 makale ornegi:", info["sampled_2024"])
    for name in FEATURES:
        print(f"  {name}: {features.get(name)}")

    missing = [name for name in FEATURES if pd.isna(features.get(name)) or not np.isfinite(float(features[name]))]
    if missing:
        print("\nTAHMIN URETILMEDI: Eksik/gecersiz ozellikler:", ", ".join(missing))
        return
    if features["citation_sample_size"] < 20:
        print("\nTAHMIN URETILMEDI: Atif orneklemi 20 makaleden az.")
        print("Bu 20 siniri ihtiyatli bir politika esigidir; dogrulanmis model esigi degildir.")
        return

    package = joblib.load(V6_MODEL)  # trusted LOCAL model package from this project
    names = list(package.get("features") or [])
    if names != FEATURES:
        raise ValueError(f"V6 modelinin ozellik sirasi uyumsuz: {names}")
    expert = "declining" if features["growth_3y_pct"] < 0 else "other"
    frame = pd.DataFrame([{name: features[name] for name in names}], columns=names)
    model = package["models"][expert]
    classes = list(model.classes_)
    if 1 not in classes:
        raise RuntimeError("Uzman modelin pozitif sinif kimligi yok.")
    score = float(model.predict_proba(frame)[0, classes.index(1)])
    threshold = float(package["threshold"])
    print("\n=== V6 DENEYSEL YUKSELIS TAHMINI ===")
    print("Uzman:", expert)
    print("Tahmin:", "Guclu yukselis sinifina girebilir" if score >= threshold else "Guclu yukselis sinifina girmeyebilir")
    print("Model skoru:", round(score, 4))
    print("Esik:", threshold)
    print("UYARI: Skor kalibre edilmis olasilik DEGILDIR.")
    print("UYARI: OpenAlex zaman icinde revize olur; yeni Topic uzerinde bagimsiz basari kanitlanmadi.")


def main() -> None:
    p = argparse.ArgumentParser()
    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--self-test", action="store_true")
    selection.add_argument("--query")
    selection.add_argument("--topic-id")
    args = p.parse_args()
    if args.self_test:
        parity_check()
        print("MODEL VE VERI DOSYALARI DEGISTIRILMEDI.")
        return
    if args.topic_id:
        score_topic(args.topic_id)
        return
    query = args.query.strip()
    if not 2 <= len(query) <= 150:
        p.error("Sorgu 2-150 karakter olmali.")
    with requests.Session() as session:
        found = resolve(session, query)
    print("Sorgu:", query)
    print("Eslesme:", found.mode, "|", found.matched_name)
    if found.mode == "local_topic":
        print("Kayitli konu. Mevcut /predictions/v6/{topic_id} API'sini kullanin.")
        return
    if found.mode != "openalex_topic":
        print("V6 TAHMINI URETILMEDI: Bu sorgu Topic degil,", found.mode)
        print("Keyword/baslik aramasi V6'nin primary_topic egitimiyle uyumlu degil.")
        if found.candidates:
            print("Benzer Topic adaylari (otomatik secilmedi):")
            for tid, name in found.candidates:
                print(" -", tid, name)
        return
    score_topic(found.entity_id)


if __name__ == "__main__":
    main()
