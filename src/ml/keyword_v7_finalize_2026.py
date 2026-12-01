"""ResearchRadar V7 keyword release: checkpointed 2025 citations + final 2026 scores.

Run: python -m src.ml.keyword_v7_finalize_2026

Historical 2019-2024 labels are learned (2024 labels observe 2025 publications).
2025 feature rows use ONLY publications through 2025 and citations through 2025;
2026 ground truth is never used. Scores are NOT calibrated probabilities.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier

from src.ml.keyword_ml_pilot_v1 import (
    FEATURES as PUBLICATION_FEATURES,
    MIN_PUBLICATIONS,
    features_and_targets,
    read_source,
)
from src.ml.keyword_v7_citations_compare import (
    ALL_FEATURES,
    CITATION_FEATURES,
    SOURCE_METHOD,
    build_dataset,
)
from src.ingestion.keyword_citations_collect_v7 import (
    load_or_fetch, citation_metrics, SAMPLE_N,
)

ROOT = Path(__file__).resolve().parents[2]
CURRENT_CITATIONS = ROOT / 'data/processed/keyword_citation_features_v7_2025.csv'
PREDICTIONS = ROOT / 'data/processed/keyword_v7_predictions_2026.csv'
MODEL_PATH = ROOT / 'models/v7_keyword_rf_2026_candidate.joblib'
META_PATH = ROOT / 'models/v7_keyword_rf_2026_candidate.metadata.json'
KEYS = ['keyword_id', 'year']
CITATION_COLUMNS = [
    'keyword_id', 'keyword_name', 'sampling_band', 'year', 'publication_count',
    *CITATION_FEATURES, 'citation_works_sampled', 'citation_source_method'
]
PREDICTION_COLUMNS = [
    'keyword_id', 'keyword_name', 'sampling_band', 'feature_year', 'prediction_year',
    'publication_count_2024', 'publication_count_2025', 'growth_2025_pct',
    'citation_sample_size', 'citation_velocity_1y', 'citation_velocity_median',
    'early_citation_mean', 'model_score', 'strong_candidate_050',
    'watch_candidate_0375', 'score_type', 'model_version'
]


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)


def atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def read_inference_rows() -> pd.DataFrame:
    src = read_source()
    features = features_and_targets(src)
    rows = features.loc[
        features['year'].eq(2025)
        & features['publication_count'].ge(MIN_PUBLICATIONS)
        & features[PUBLICATION_FEATURES].notna().all(axis=1),
        ['keyword_id', 'keyword_name', 'sampling_band', 'year',
         'publication_count', *[c for c in PUBLICATION_FEATURES if c != 'publication_count']]
    ].copy().sort_values('keyword_id').reset_index(drop=True)
    if rows.empty or rows.duplicated(KEYS).any():
        raise ValueError('2025 inference dataset empty or contains duplicate keys')
    if not features.loc[features['year'].eq(2025), 'target_strong_growth'].isna().all():
        raise ValueError('2025 target must not be available: possible leakage')
    return rows


def read_saved_citations() -> pd.DataFrame:
    if not CURRENT_CITATIONS.is_file():
        return pd.DataFrame(columns=CITATION_COLUMNS)
    saved = pd.read_csv(CURRENT_CITATIONS, dtype={'keyword_id': str}, encoding='utf-8-sig')
    if set(saved.columns) != set(CITATION_COLUMNS):
        raise ValueError('2025 citation CSV schema mismatch: will not overwrite')
    if saved.duplicated(KEYS).any() or not saved['year'].eq(2025).all():
        raise ValueError('2025 citation CSV has unexpected years or duplicate keys')
    if not saved['citation_source_method'].eq(SOURCE_METHOD).all():
        raise ValueError('2025 citation method version mismatch')
    return saved[CITATION_COLUMNS].copy()


def collect_2025_citations(rows: pd.DataFrame) -> pd.DataFrame:
    """Use existing validated cohort sampler and atomic raw-JSON cache.

    Each row t=2025 samples papers from publication_year=2024 and counts
    citations in 2024/2025 only. This avoids future-outcome leakage.
    """
    previous = read_source()
    prev_year = previous.loc[previous['year'].eq(2024)].set_index('keyword_id')['publication_count']
    saved = read_saved_citations()
    eligible_keys = set(rows['keyword_id'])
    if not set(saved['keyword_id']).issubset(eligible_keys):
        raise ValueError('Saved 2025 citations contain keywords outside eligible 2025 rows')
    pending = rows.loc[~rows['keyword_id'].isin(set(saved['keyword_id']))]
    print(f'2025 atif: gereken={len(rows)}, kaydedilmis={len(saved)}, eksik={len(pending)}', flush=True)
    stats = {'api': 0, 'cache': 0, 'zero_cohorts': 0}
    if not pending.empty:
        with requests.Session() as session:
            for position, row in enumerate(pending.itertuples(index=False), 1):
                keyword_id = str(row.keyword_id)
                previous_publications = int(prev_year.loc[keyword_id])
                works = load_or_fetch(session, keyword_id, 2024, previous_publications, stats)
                m = citation_metrics(works, 2024)
                if int(m['citation_sample_size']) < 1:
                    raise ValueError(f'No usable 2025 citation cohort for {keyword_id}. '
                                     'Raw sample is cached; review it instead of silently imputing zero.')
                record = {
                    'keyword_id': keyword_id,
                    'keyword_name': str(row.keyword_name),
                    'sampling_band': str(row.sampling_band),
                    'year': 2025,
                    'publication_count': int(row.publication_count),
                    **{c: m[c] for c in CITATION_FEATURES},
                    'citation_works_sampled': m['citation_works_sampled'],
                    'citation_source_method': m['citation_source_method'],
                }
                block = pd.DataFrame([record], columns=CITATION_COLUMNS)
                saved = block if saved.empty else pd.concat([saved, block], ignore_index=True)
                atomic_csv(saved.sort_values('keyword_id'), CURRENT_CITATIONS)
                if position <= 3 or position % 25 == 0 or position == len(pending):
                    print(f'  [{position}/{len(pending)}] {keyword_id}: '
                          f'api={stats["api"]}, cache={stats["cache"]}', flush=True)
    saved = read_saved_citations()
    if len(saved) != len(rows) or set(saved['keyword_id']) != eligible_keys:
        raise ValueError(f'2025 citations incomplete: got {len(saved)}, need {len(rows)}')
    if not np.isfinite(saved[CITATION_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError('2025 citation feature contains NaN / infinity')
    if (saved[CITATION_FEATURES].to_numpy(dtype=float) < 0).any():
        raise ValueError('2025 citation features contain negative values')
    if not saved['publication_count'].astype(int).set_axis(saved['keyword_id']).sort_index().equals(
        rows.set_index('keyword_id')['publication_count'].astype(int).sort_index()
    ):
        raise ValueError('2025 publication counts disagree between source and citations')
    print(f'2025 atif tam: {len(saved)}. Yeni OpenAlex API={stats["api"]}, cache={stats["cache"]}', flush=True)
    return saved


def fit_and_score(training: pd.DataFrame, inference: pd.DataFrame, citations: pd.DataFrame) -> tuple[RandomForestClassifier, pd.DataFrame]:
    required_years = {2019, 2020, 2021, 2022, 2023, 2024}
    if set(training['year']) != required_years:
        raise ValueError('Training years must be exactly 2019-2024')
    if not (training['year'] < 2025).all() or not inference['year'].eq(2025).all():
        raise ValueError('Train / 2025 inference year separation failed')
    if list(ALL_FEATURES) != list(PUBLICATION_FEATURES) + list(CITATION_FEATURES):
        raise ValueError('Feature order differs from comparison experiment')
    training = training.copy()
    training['target_strong_growth'] = training['target_strong_growth'].astype(int)
    if training['target_strong_growth'].nunique() != 2:
        raise ValueError('Training target must have both classes')
    merged = inference.merge(
        citations[['keyword_id', 'year', 'publication_count', *CITATION_FEATURES]],
        on=KEYS, how='inner', validate='one_to_one', suffixes=('', '_citation'),
    )
    if len(merged) != len(inference):
        raise ValueError('Inference citation join lost rows')
    if not np.array_equal(merged['publication_count'], merged['publication_count_citation']):
        raise ValueError('Citation / publication count mismatch at inference')
    merged.drop(columns=['publication_count_citation'], inplace=True)
    if merged[ALL_FEATURES].isna().any().any():
        raise ValueError('Missing 2025 model inputs')
    model = RandomForestClassifier(
        n_estimators=250, min_samples_leaf=4, max_features=0.8,
        class_weight='balanced', random_state=42, n_jobs=-1,
    )
    model.fit(training[ALL_FEATURES], training['target_strong_growth'])
    scores = model.predict_proba(merged[ALL_FEATURES])[:, list(model.classes_).index(1)]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Invalid model scores')
    publication_2024 = read_source().loc[lambda x: x['year'].eq(2024),
                                              ['keyword_id', 'publication_count']]
    publication_2024 = publication_2024.rename(columns={'publication_count': 'publication_count_2024'})
    merged = merged.merge(publication_2024, on='keyword_id', validate='one_to_one', how='left')
    if merged['publication_count_2024'].isna().any():
        raise ValueError('2024 publication counts missing')
    merged = merged.rename(columns={
        'publication_count': 'publication_count_2025',
        'growth_1y_pct': 'growth_2025_pct',
    })
    merged['feature_year'] = 2025
    merged['prediction_year'] = 2026
    merged['model_score'] = scores.astype(float)
    merged['strong_candidate_050'] = (scores >= .50).astype(int)
    merged['watch_candidate_0375'] = (scores >= .375).astype(int)
    merged['score_type'] = 'uncalibrated_random_forest_score'
    merged['model_version'] = 'v7_keyword_publication_citation_2026_candidate'
    result = merged[PREDICTION_COLUMNS].sort_values(
        ['model_score', 'keyword_id'], ascending=[False, True]
    ).reset_index(drop=True)
    return model, result


def main() -> None:
    print('=== RESEARCHRADAR V7: 2026 DENEYSEL KEYWORD TAHMINLERI ===', flush=True)
    print('Yeni veri seti yok; 2025 ozellik atiflari eksikse yalnizca o yil tamamlanir.', flush=True)
    training = build_dataset()  # 2019-2024, checked against existing reference experiment
    print(f'Egitim: {len(training)} satir, {training["keyword_id"].nunique()} Keyword', flush=True)
    future = read_inference_rows()
    print(f'2025 uygun Keyword: {len(future)} / 401 (yayin >= {MIN_PUBLICATIONS})', flush=True)
    citations = collect_2025_citations(future)
    model, scores = fit_and_score(training, future, citations)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    tmp_model = MODEL_PATH.with_suffix(MODEL_PATH.suffix + '.tmp')
    joblib.dump({
        'model': model, 'features': list(ALL_FEATURES),
        'label': 'positive next-year growth AND >= eligible annual median + 5pp',
        'feature_year': 2025, 'prediction_year': 2026,
        'train_years': [2019, 2020, 2021, 2022, 2023, 2024],
        'uncalibrated': True,
    }, tmp_model)
    tmp_model.replace(MODEL_PATH)
    atomic_csv(scores, PREDICTIONS)
    atomic_json({
        'training_rows': len(training),
        'training_keywords': int(training['keyword_id'].nunique()),
        'inference_keywords': len(scores),
        'strong_candidate_050': int(scores['strong_candidate_050'].sum()),
        'watch_candidate_0375': int(scores['watch_candidate_0375'].sum()),
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'score_is_calibrated_probability': False,
        'features': list(ALL_FEATURES),
        'caveats': [
            '2024 evaluation was previously inspected, not an independent holdout.',
            'Historical OpenAlex citation counts can be retrospectively revised.',
            'Targeted 401-keyword sample is not representative of all OpenAlex Keywords.',
            'Model score is not a calibrated probability.',
        ],
    }, META_PATH)
    print(f'Model kaydedildi: {MODEL_PATH}', flush=True)
    print(f'2026 adaylari: {len(scores)} | >=.50: {int(scores["strong_candidate_050"].sum())} '
          f'| >=.375: {int(scores["watch_candidate_0375"].sum())}', flush=True)
    print(f'CSV kaydedildi: {PREDICTIONS}', flush=True)
    print('\nIlk 10 Keyword:', flush=True)
    print(scores[['keyword_name', 'model_score', 'strong_candidate_050']].head(10).to_string(index=False), flush=True)
    print('NOT: Skorlar kalibre edilmis olasilik DEGIL. 2026 gercek sonucu bilinmiyor.', flush=True)
    print('V5/V6, API ve dashboard bu komut tarafindan degistirilmedi.', flush=True)


if __name__ == '__main__':
    main()
