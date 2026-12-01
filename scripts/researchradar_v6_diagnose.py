r"""ResearchRadar V6: label-consistency and false-negative diagnostic (read only).

Place this file in the ResearchRadar project root and run:
    .\.venv\Scripts\python.exe researchradar_v6_diagnose.py

No model, API, dashboard, or source CSV is modified. 2024 was already
inspected in prior work and is NOT an independent holdout.
"""
from __future__ import annotations

# Run this script from the repository root.
from pathlib import Path as _RRPath
import sys as _rr_sys
_rr_root = _RRPath(__file__).resolve().parents[1]
if _RRPath.cwd().resolve() != _rr_root:
    raise SystemExit("Run from ResearchRadar root.")
_rr_sys.path.insert(0, str(_rr_root))


import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.ml import train_v6_experts as base
from src.ml.train_v6_experts_2024_candidate import build_2024_labels


def check_target_labels(training: pd.DataFrame, source: pd.DataFrame) -> None:
    """Rebuild 2020-2023 targets from publication counts for the full 1500 topics.

    Domain median is computed before removing rows with missing ML features.
    Positive definition: next-year growth >0 and >= domain median + 5 points.
    """
    years = (2020, 2021, 2022, 2023)
    left = source.loc[source['year'].isin(years),
                      ['topic_id', 'year', 'domain', 'publication_count']].copy()
    right = source.loc[source['year'].isin(tuple(y + 1 for y in years)),
                       ['topic_id', 'year', 'publication_count']].copy()
    right['year'] = right['year'] - 1
    right = right.rename(columns={'publication_count': 'future_count'})
    source_pair = left.merge(right, on=['topic_id', 'year'],
                             how='left', validate='one_to_one')
    source_pair['publication_count'] = pd.to_numeric(source_pair['publication_count'], errors='coerce')
    source_pair['future_count'] = pd.to_numeric(source_pair['future_count'], errors='coerce')
    denom = source_pair['publication_count'].where(source_pair['publication_count'] > 0)
    source_pair['next_growth'] = (
        (source_pair['future_count'] - source_pair['publication_count']) / denom * 100
    ).replace([np.inf, -np.inf], np.nan)
    source_pair['domain_future_median'] = (
        source_pair.groupby(['year', 'domain'])['next_growth'].transform('median')
    )
    source_pair['expected_label'] = (
        source_pair['next_growth'].gt(0)
        & source_pair['next_growth'].ge(source_pair['domain_future_median'] + 5)
    ).astype('int8')
    # Do not silently label examples with undefined next-year growth.
    labelled = source_pair.dropna(subset=['next_growth', 'domain_future_median'])
    comparison = training.merge(
        labelled[['topic_id', 'year', 'next_growth', 'domain_future_median', 'expected_label']],
        on=['topic_id', 'year'], how='left', validate='one_to_one', indicator=True,
    )
    missing = comparison['_merge'].ne('both')
    checked = comparison.loc[~missing].copy()
    mismatch = checked[base.TARGET].astype(int).ne(checked['expected_label'])
    print('\n=== 1. HEDEF ETIKETI TUTARLILIGI ===')
    print('Egitimdeki konu-yil:', len(training))
    print('Kaynak sayimlarla tekrar hesaplanabilen:', len(checked))
    print('Kontrol edilemeyen (eksik/sifir payda):', int(missing.sum()))
    print('UYUSMAYAN ETIKET:', int(mismatch.sum()))
    if mismatch.any():
        cols = ['topic_id', 'year', 'domain', 'next_growth',
                'domain_future_median', base.TARGET, 'expected_label']
        print('\nIlk 12 etiket uyusmazligi:')
        print(checked.loc[mismatch, cols].head(12).round(3).to_string(index=False))
        print('UYARI: Bu uyusmazliklarin veri surumu/etiket hesabi kaynaklari incelenmeli.')
    if missing.any():
        print('Kontrol edilemeyen ilk konu-yil ornekleri:')
        print(comparison.loc[missing, ['topic_id', 'year']].head(8).to_string(index=False))
    if (len(checked) > 0) and not mismatch.any():
        print('ETIKET TESTI GECTI: Hesaplanabilen satirlarin tamami eslesiyor.')
    # Return indicator via console only: no learned thresholds chosen on this data.


def score_experts(experts: dict, rows: pd.DataFrame) -> np.ndarray:
    scores = np.full(len(rows), np.nan)
    decline = rows['growth_3y_pct'].lt(0).to_numpy()
    for name, mask in [('declining', decline), ('other', ~decline)]:
        if mask.any():
            scores[mask] = experts[name].predict_proba(
                rows.loc[mask, base.FEATURE_COLUMNS]
            )[:, 1]
    if not np.isfinite(scores).all():
        raise ValueError('Tahmin skorunda NaN/sonsuz deger.')
    return scores


def stats_line(y: np.ndarray, p: np.ndarray) -> str:
    return (f'n={len(y)}, gercek_1={int(y.sum())}, '
            f'tahmin_1={int(p.sum())}, '
            f'recall={recall_score(y, p, zero_division=0):.4f}, '
            f'precision={precision_score(y, p, zero_division=0):.4f}')


def diagnose_one_year(all_rows: pd.DataFrame, val_year: int) -> None:
    val = all_rows.loc[all_rows['year'].eq(val_year)].copy().reset_index(drop=True)
    train = all_rows.loc[all_rows['year'].between(2020, val_year - 1)].copy()
    if len(val) < 1400 or train.empty or val_year in train['year'].values:
        raise ValueError(f'{val_year}: train/validation bolunmesi gecersiz.')
    if val[base.FEATURE_COLUMNS + [base.TARGET]].isna().any().any():
        raise ValueError(f'{val_year}: eksik model girdisi.')
    experts = base.train_experts(train)
    score = score_experts(experts, val)
    y = val[base.TARGET].to_numpy(dtype=int)
    p = (score >= base.THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    print(f'\n=== 2. {val_year} OZELLIKLERI -> {val_year+1} ETIKETI (TANI AMAÇLI) ===')
    print('Egitim yillari:', sorted(train['year'].unique().tolist()))
    print('Dogrulama konulari:', len(val))
    print('Gercek pozitif orani: %{:.2f}'.format(100 * y.mean()))
    print('Tahmin pozitif orani: %{:.2f}'.format(100 * p.mean()))
    print(f'Karisiklik matrisi: TN={tn} FP={fp} FN={fn} TP={tp}')
    print(f'Macro-F1={f1_score(y,p,average="macro"):.4f} '
          f'Recall={recall_score(y,p):.4f} '
          f'Precision={precision_score(y,p,zero_division=0):.4f} '
          f'AP={average_precision_score(y,score):.4f} '
          f'AP taban_orani={y.mean():.4f}')

    decline = val['growth_3y_pct'].lt(0).to_numpy()
    print('\n--- Uzman/gerileme alt gruplari ---')
    for name, mask in [('declining', decline), ('other', ~decline)]:
        print(name, ':', stats_line(y[mask], p[mask]))
        # Misses are only among actual positives.
        pos = mask & (y == 1)
        print('  Pozitif kacirilma sayisi:', int((pos & (p == 0)).sum()),
              '/', int(pos.sum()))
    if 'domain' in val.columns:
        print('\n--- Alan bazinda hata ---')
        rows = []
        for domain, indices in val.groupby('domain').indices.items():
            yy, pp = y[indices], p[indices]
            rows.append({
                'Domain': domain,
                'N': len(yy), 'Pozitif': int(yy.sum()),
                'FN': int(((yy == 1) & (pp == 0)).sum()),
                'FP': int(((yy == 0) & (pp == 1)).sum()),
                'Recall': round(recall_score(yy, pp, zero_division=0), 4),
            })
        print(pd.DataFrame(rows).sort_values('Recall').to_string(index=False))

    missed = score[(y == 1) & (p == 0)]
    caught = score[(y == 1) & (p == 1)]
    print('\n--- Gercek pozitiflerin skorlari ---')
    if len(missed):
        print('Kacirilan pozitif skor medyani:', round(float(np.median(missed)), 4))
        print('0.40-0.50 araliginda kacirilan:', int(((missed >= .40) & (missed < .50)).sum()))
        print('0.00-0.20 araliginda kacirilan:', int((missed < .20).sum()))
    if len(caught):
        print('Yakalanan pozitif skor medyani:', round(float(np.median(caught)), 4))
    k = 50
    top_idx = np.argsort(-score)[:k]
    print(f'Ilk {k} skor icinde gercek pozitif:', int(y[top_idx].sum()),
          f'| Precision@{k}={y[top_idx].mean():.4f}')


def main() -> None:
    source = pd.read_csv(base.INFERENCE_PATH, dtype={'topic_id': str})
    training = base.load_training()
    base.check_unique(source, 'Tam V6')
    check_target_labels(training, source)
    recent = build_2024_labels(source)
    all_rows = pd.concat([training, recent], ignore_index=True)
    base.check_unique(all_rows, 'Tanisal egitim')
    for yr in (2023, 2024):
        diagnose_one_year(all_rows, yr)
    print('\n=== 3. YORUM SINIRI ===')
    print('2024 verileri daha once incelendi; bu bagimsiz test DEGILDIR.')
    print('2025 yayin sayilari yalnizca 2024 hedef etiketleri icin kullanildi.')
    print('Eski OpenAlex verilerinin bugunden geriye donuk revizyonlari bu testle elenmez.')
    print('HICBIR MODEL, CSV, API VE DASHBOARD DOSYASI DEGISTIRILMEDI.')


if __name__ == '__main__':
    main()
