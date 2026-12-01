r"""ResearchRadar: Does adding the newest available labelled year help V6 experts?

Put this file in src/ml, run from project root:
    .\.venv\Scripts\python.exe -m src.ml.evaluate_v6_recent_year_effect

Read-only rolling historical evaluation. 2025 publication counts are read
solely to construct ground-truth labels for the 2024 -> 2025 transition,
not as model inputs when predicting from 2024 features.
2024 has previously been inspected, so this is diagnostic, not a blind holdout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score
)

from src.ml import train_v6_experts as base
from src.ml.train_v6_experts_2024_candidate import build_2024_labels


def predict_experts(experts, val):
    valid = val.reset_index(drop=True)
    scores = np.empty(len(valid), dtype=float)
    down = valid['growth_3y_pct'].lt(0).to_numpy()
    for name, mask in [('declining', down), ('other', ~down)]:
        if mask.any():
            scores[mask] = experts[name].predict_proba(
                valid.loc[mask, base.FEATURE_COLUMNS]
            )[:, 1]
    return scores


def main():
    old = base.load_training()
    source = pd.read_csv(base.INFERENCE_PATH, dtype={'topic_id': str})
    labelled_2024 = build_2024_labels(source)
    all_rows = pd.concat([old, labelled_2024], ignore_index=True)
    base.check_unique(all_rows, 'Tarihli egitim/verifikasyon')
    if set(all_rows['year'].unique()) != {2020, 2021, 2022, 2023, 2024}:
        raise ValueError('Beklenmeyen yil dizisi.')
    if all_rows[base.FEATURE_COLUMNS + [base.TARGET]].isna().any().any():
        raise ValueError('Eksik girdi veya etiket var.')

    results = []
    for year in (2022, 2023, 2024):
        val = all_rows.loc[all_rows['year'].eq(year)].copy()
        if len(val) < 1400 or val[base.TARGET].nunique() != 2:
            raise ValueError(f'{year}: dogrulama seti uygun degil.')
        y = val[base.TARGET].to_numpy(dtype=int)
        down = val['growth_3y_pct'].lt(0).to_numpy()
        for recent in (False, True):
            # When forecasting feature-year `year`, year-1 labels are available.
            # The shorter model deliberately leaves out that newest labelled year.
            cutoff = year - (1 if recent else 2)
            train = all_rows.loc[
                all_rows['year'].between(2020, cutoff)
            ].copy()
            if train.empty or train['year'].max() >= year:
                raise AssertionError('Gelecekten egitim verisi kullanildi.')
            print(f'\n{year} icin {"GUNCEL" if recent else "BIR YIL ESKI"} egitim: '
                  f'2020-{cutoff}, {len(train)} satir')
            experts = base.train_experts(train)
            score = predict_experts(experts, val)
            pred = (score >= base.THRESHOLD).astype(int)
            subgroup = down & (y == 1)
            results.append({
                'Dogrulama': year,
                'Egitim': f'2020-{cutoff}',
                'Yontem': 'Guncel_yil_eklendi' if recent else 'Son_yil_eklenmedi',
                'Macro_F1': f1_score(y, pred, average='macro'),
                'Recall': recall_score(y, pred, zero_division=0),
                'Precision': precision_score(y, pred, zero_division=0),
                'AP': average_precision_score(y, score),
                'Gerileyen_pozitif_Recall': float(pred[subgroup].mean()) if subgroup.any() else np.nan,
                'Pozitif_tahmin_%': 100 * pred.mean(),
                'Gercek_pozitif_%': 100 * y.mean(),
            })

    out = pd.DataFrame(results)
    cols = ['Dogrulama', 'Yontem', 'Egitim', 'Macro_F1', 'Recall',
            'Precision', 'AP', 'Gerileyen_pozitif_Recall',
            'Pozitif_tahmin_%', 'Gercek_pozitif_%']
    print('\n=== HER YIL AYNI DOGRULAMA KONULARIYLA KARSILASTIRMA ===')
    print(out[cols].round(4).to_string(index=False))
    print('\n=== ORTALAMALAR (3 YILLIK) ===')
    averages = out.groupby('Yontem')[
        ['Macro_F1', 'Recall', 'Precision', 'AP',
         'Gerileyen_pozitif_Recall', 'Pozitif_tahmin_%']
    ].mean()
    print(averages.round(4).to_string())
    print('\nDIKKAT: 2024 daha once incelendi. Bu bagimsiz bir test DEGILDIR.')
    print('2026 gercek etiketleri olmadan yeni adayin daha iyi oldugu kanitlanamaz.')
    print('HICBIR MODEL, CSV, API VE DASHBOARD DOSYASI DEGISTIRILMEDI.')


if __name__ == '__main__':
    main()
