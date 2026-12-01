"""On-demand V7 scoring for an exact OpenAlex Keyword slug.

The released model is reused WITHOUT retraining. Only 2016-2025 publication
counts and citations accumulated by the end of 2025 are inference features.
Dynamic results are explicitly out-of-sample relative to the targeted 401
Keyword training catalog; no accuracy or calibration claim is made.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

from src.ingestion.resolve_research_query import Resolution, fetch_counts
from src.ingestion.keyword_citations_collect_v7 import load_or_fetch, citation_metrics
from src.ml.keyword_ml_pilot_v1 import (
    FEATURES as PUBLICATION_FEATURES,
    MIN_PUBLICATIONS,
    features_and_targets,
)
from src.ml.keyword_v7_citations_compare import ALL_FEATURES, CITATION_FEATURES
from src.ml.shap_explanations import explain, unavailable

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / 'models/v7_keyword_rf_2026_candidate.joblib'
CACHE_DIR = ROOT / 'data/processed/v7_dynamic_keyword_2026'
CACHE_LIFETIME_SECONDS = 7 * 24 * 60 * 60
SLUG = re.compile(r'[a-z0-9]+(?:-[a-z0-9]+)*\Z')
_LOCK = threading.RLock()


@lru_cache(maxsize=3)
def _load_model(model_mtime_ns: int):
    if not MODEL_PATH.is_file():
        raise RuntimeError('V7 kaydedilmis model dosyasi bulunamadi.')
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or list(bundle.get('features') or []) != list(ALL_FEATURES):
        raise RuntimeError('V7 modelindeki ozellik sirasi mevcut kodla uyusmuyor.')
    if bundle.get('feature_year') != 2025 or bundle.get('prediction_year') != 2026:
        raise RuntimeError('V7 model yili beklenenden farkli.')
    model = bundle.get('model')
    if model is None or not callable(getattr(model, 'predict_proba', None)):
        raise RuntimeError('V7 model bundle bicimi gecersiz.')
    if list(getattr(model, 'classes_', [])) != [0, 1]:
        raise RuntimeError('V7 pozitif sinif kodu uyusmuyor.')
    return model


def _read_cache(slug: str, model_stamp: int) -> dict | None:
    path = CACHE_DIR / f'{slug}.json'
    if not path.is_file():
        return None
    try:
        if time.time() - path.stat().st_mtime > CACHE_LIFETIME_SECONDS:
            return None
        cached = json.loads(path.read_text(encoding='utf-8'))
        if (cached.get('keyword_id') == slug
                and cached.get('model_stamp') == model_stamp
                and cached.get('prediction_year') == 2026
                and isinstance(cached.get('result'), dict)):
            return cached['result']
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None
    return None


def _write_cache(slug: str, model_stamp: int, result: dict) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / f'{slug}.json'
    temp = dest.with_suffix('.json.tmp')
    temp.write_text(json.dumps({
        'keyword_id': slug,
        'model_stamp': model_stamp,
        'prediction_year': 2026,
        'result': result,
    }, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(dest)


def _not_available(slug: str, counts: dict[int, int], reason: str) -> dict:
    old = int(counts[2024])
    latest = int(counts[2025])
    return {
        'keyword_id': slug,
        'keyword_name': slug.replace('-', ' '),
        'prediction_year': 2026,
        'feature_year': 2025,
        'prediction_available': False,
        'inference_source': 'on_demand_keyword',
        'reason': reason,
        'eligibility': {
            'min_publications_2025': MIN_PUBLICATIONS,
            'publications_2025': latest,
            'publications_2024': old,
        },
        'observed_trend': {
            'publication_count_2024': old,
            'publication_count_2025': latest,
            'growth_2025_pct': round(100 * (latest - old) / old, 2) if old else None,
        },
        'warning': 'Veri yetersizligi, konunun degerli olmadigi veya kesinlikle yukselmeyecegi anlamina gelmez.',
    }


def _calculate(slug: str, model) -> dict:
    with requests.Session() as session:
        found = Resolution(
            query=slug, matched_name=slug.replace('-', ' '),
            mode='openalex_keyword', entity_id=slug, candidates=[],
        )
        counts = fetch_counts(session, found)
        if sorted(counts) != list(range(2016, 2026)):
            raise ValueError('2016-2025 yillik yayin serisi tam degil.')
        if any(not isinstance(x, int) or x < 0 for x in counts.values()):
            raise ValueError('OpenAlex negatif/gecersiz yayin sayisi dondurdu.')

        # EXACTLY the same publication feature implementation as V7 training.
        yearly = pd.DataFrame([{
            'keyword_id': slug,
            'keyword_name': slug.replace('-', ' '),
            'sampling_band': 'dynamic_external_keyword',
            'year': year,
            'publication_count': counts[year],
        } for year in range(2016, 2026)])
        enriched = features_and_targets(yearly)
        feature_row = enriched.loc[enriched['year'].eq(2025)].iloc[0]
        if counts[2025] < MIN_PUBLICATIONS:
            return _not_available(
                slug, counts,
                f'2025 yilinda {counts[2025]} yayin var. V7 modeli icin 2025 yayin sayisi '
                f'en az {MIN_PUBLICATIONS} olmali (10 yillik toplam yeterli sayilmaz).',
            )
        missing = [col for col in PUBLICATION_FEATURES
                   if not pd.notna(feature_row[col]) or not math.isfinite(float(feature_row[col]))]
        if missing:
            return _not_available(
                slug, counts,
                '2025 icin gerekli gecmis buyume ozellikleri hesaplanamiyor '
                f'({", ".join(missing)}). Onceki yillarda sifir veya eksik yayin olabilir.',
            )
        if int(counts[2024]) < 1:
            return _not_available(slug, counts, '2024 makale kohortu yok; atif ozellikleri hesaplanamiyor.')

        # Reuse the EXACT 80-work sampler and 2024/2025 citation window from V7.
        stats = {'api': 0, 'cache': 0, 'zero_cohorts': 0}
        works = load_or_fetch(session, slug, 2024, int(counts[2024]), stats)
        citations = citation_metrics(works, 2024)
        values = {col: float(feature_row[col]) for col in PUBLICATION_FEATURES}
        values.update({col: float(citations[col]) for col in CITATION_FEATURES})
        if int(citations['citation_sample_size']) <= 0 or not all(math.isfinite(v) for v in values.values()):
            return _not_available(
                slug, counts,
                '2024 makalelerinden gecerli tarihsel atif orneklemi elde edilemedi; '
                'eksik atiflar sifir kabul edilerek tahmin uretilmedi.',
            )
        if any(values[col] < 0 for col in CITATION_FEATURES):
            raise ValueError('Atif ozellikleri negatif olamaz.')
        vector = pd.DataFrame([{name: values[name] for name in ALL_FEATURES}], columns=ALL_FEATURES)
        score = float(model.predict_proba(vector)[0, 1])
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('V7 model skoru gecersiz.')

    return {
        'keyword_id': slug,
        'keyword_name': slug.replace('-', ' '),
        'feature_year': 2025,
        'prediction_year': 2026,
        'prediction_available': True,
        'inference_source': 'on_demand_keyword',
        'exploratory_outside_training_catalog': True,
        'model': 'v7_keyword_publication_citation_2026_candidate',
        'model_score': round(score, 6),
        'explanation': explain(model, vector, score),
        'feature_vector': values,
        'score_interpretation': 'Uncalibrated experimental ranking score, NOT probability',
        'candidate_status': (
            'strong_candidate' if score >= .5 else
            'watch_candidate' if score >= .375 else 'lower_signal'
        ),
        'observed_trend': {
            'publication_count_2024': int(counts[2024]),
            'publication_count_2025': int(counts[2025]),
            'growth_2025_pct': round(100 * (counts[2025] - counts[2024]) / counts[2024], 2),
        },
        'citation_sample': {
            'works': int(citations['citation_sample_size']),
            'velocity_2025_mean': round(values['citation_velocity_1y'], 6),
            'velocity_2025_median': round(values['citation_velocity_median'], 6),
            'early_citation_mean': round(values['early_citation_mean'], 6),
            'cohort_publication_year': 2024,
            'citation_cutoff_year': 2025,
        },
        'warning': (
            'Bu Keyword hedefli 401 Keyword egitim katalogu disindadir. '
            'Modelin bu tur yeni Keywordlerdeki basarisi ayrica dogrulanmadi; '
            'skor % olasilik veya kesinlik degildir. '
            'OpenAlex gecmise donuk indeks guncellemeleri yapabilir.'
        ),
    }


def predict_dynamic_keyword(keyword_id: str) -> dict:
    slug = keyword_id.strip().lower()
    if not SLUG.fullmatch(slug) or len(slug) > 140:
        raise ValueError('Gecersiz Keyword ID.')
    if not MODEL_PATH.is_file():
        raise RuntimeError('V7 model dosyasi yok.')
    model_stamp = MODEL_PATH.stat().st_mtime_ns
    with _LOCK:
        result = _read_cache(slug, model_stamp)
        if result is not None:
            if not result.get('prediction_available') or (result.get('explanation') or {}).get('status') == 'ok':
                return result
            if result.get('feature_vector'):
                model = _load_model(model_stamp)
                vector = pd.DataFrame([result['feature_vector']], columns=ALL_FEATURES)
                result['explanation'] = explain(model, vector, result['model_score'])
                if result['explanation']['status'] == 'ok':
                    _write_cache(slug, model_stamp, result)
                return result
            # Old cache lacks the vector. Refresh only this keyword, never invent inputs.
            # If refreshed data differs, keep the original cached score until normal expiry.
            try:
                fresh = _calculate(slug, _load_model(model_stamp))
                if (fresh.get('prediction_available') and
                        abs(fresh['model_score'] - result['model_score']) <= 1e-6 and
                        (fresh.get('explanation') or {}).get('status') == 'ok'):
                    _write_cache(slug, model_stamp, fresh)
                    return fresh
            except Exception:
                # The old score remains available if OpenAlex is temporarily unreachable.
                pass
            return {**result, 'explanation': unavailable()}
        model = _load_model(model_stamp)
        result = _calculate(slug, model)
        _write_cache(slug, model_stamp, result)
        return result
