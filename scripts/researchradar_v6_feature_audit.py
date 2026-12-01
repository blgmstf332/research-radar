r"""ResearchRadar V6: verify source feature formulas before unseen-Topic inference.

Copy to ResearchRadar project ROOT and run:
    .\.venv\Scripts\python.exe researchradar_v6_feature_audit.py

Read-only. No network access. Does not train, overwrite, or patch models/API/UI.
"""
from __future__ import annotations

# Run this script from the repository root.
from pathlib import Path as _RRPath
import sys as _rr_sys
_rr_root = _RRPath(__file__).resolve().parents[1]
if _RRPath.cwd().resolve() != _rr_root:
    raise SystemExit("Run from ResearchRadar root.")
_rr_sys.path.insert(0, str(_rr_root))


import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / 'data/samples/topic_year_counts_1500.csv'
FEATURES = ROOT / 'data/processed/topic_year_features_v4_1500_citations.csv'
SOURCE_FILES = [
    ROOT / 'src/features/publication_features_1500.py',
    ROOT / 'src/features/build_v6_citations.py',
    ROOT / 'src/ingestion/collect_work_details_1500.py',
]
QUERIES = {
    'publication_features_1500.py': ['growth_1y_pct', 'growth_2y_pct', 'growth_3y_pct', 'growth_acceleration', 'growth_stability'],
    'build_v6_citations.py': ['citation_velocity_1y', 'citation_velocity_median', 'early_citation_mean', 'citation_sample_size'],
    'collect_work_details_1500.py': ['seed', 'filter', 'sample', 'RAW_DIR'],
}


def difference(actual, predicted):
    a = np.asarray(pd.to_numeric(actual, errors='coerce'), dtype=float)
    p = np.asarray(predicted, dtype=float)
    ok = np.isfinite(a) & np.isfinite(p)
    if not ok.any():
        return 'karsilastirilamadi'
    err = np.abs(a[ok] - p[ok])
    return f'n={ok.sum()} | 0.02 toleransla eslesme=%{100 * (err <= 0.02001).mean():.1f} | medyan mutlak fark={np.median(err):.3f}'


def check_publication_parity(counts, feats):
    wide = counts.pivot(index='topic_id', columns='year', values='publication_count')
    base = feats.loc[feats['year'].eq(2025), ['topic_id', 'publication_count', 'growth_1y_pct', 'growth_2y_pct', 'growth_3y_pct', 'growth_acceleration', 'growth_stability']]
    base = base.drop_duplicates('topic_id').set_index('topic_id')
    wide = wide.reindex(base.index)
    print('\n=== 2025 YAYIN OZELLIKLERI UYUMLULUGU ===')
    print('2025 satir:', len(base))
    print('publication_count:', difference(base['publication_count'], wide[2025]))
    for lag in (1, 2, 3):
        denom = wide[2025 - lag].where(wide[2025 - lag] > 0)
        pred = ((wide[2025] - wide[2025 - lag]) / denom * 100).round(2)
        print(f'growth_{lag}y_pct:', difference(base[f'growth_{lag}y_pct'], pred))

    def annual_growth(year, rounding):
        den = wide[year - 1].where(wide[year - 1] > 0)
        val = (wide[year] - wide[year - 1]) / den * 100
        return val.round(2) if rounding else val

    print('\nIvme adaylari (hangisi veri ile daha uyumlu?):')
    for rounded in (False, True):
        a = (annual_growth(2025, rounded) - annual_growth(2024, rounded)).round(2)
        print('  son_1y - onceki_1y | ara yuvarlama=', rounded, '|', difference(base['growth_acceleration'], a))
    print('\nDalgalanma adaylari (son 3 adet yillik buyumenin std degeri):')
    for rounded in (False, True):
        g = pd.concat([annual_growth(y, rounded) for y in (2023, 2024, 2025)], axis=1)
        for ddof in (0, 1):
            pred = g.std(axis=1, ddof=ddof).round(2)
            print(f'  std ddof={ddof}, ara yuvarlama={rounded} |', difference(base['growth_stability'], pred))

    print('\n=== 2025 ATIF OZELLIKLERI ===')
    cols = ['citation_sample_size', 'citation_velocity_1y', 'citation_velocity_median', 'early_citation_mean']
    for col in cols:
        print(f'{col}: eksik={base.index.size - feats.loc[feats.year.eq(2025), col].count()}')
    sampled = feats.loc[feats.year.eq(2025), cols]
    print('2025 orneklem buyuklugu ilk 10 frekans:')
    print(sampled['citation_sample_size'].value_counts(dropna=False).head(10).to_string())


def print_source_excerpt(path):
    print(f'\n=== KOD REFERANSI: {path.relative_to(ROOT)} ===')
    if not path.exists():
        print('UYARI: Bu dosya bulunamadi. Tam ozellik uyumlulugunu dogrulayamayiz.')
        return
    source = path.read_text(encoding='utf-8-sig')
    try:
        ast.parse(source, filename=str(path))
    except SyntaxError as error:
        print('KAYNAK PYTHON SOZDIZIMI HATALI:', error)
        return
    lines = source.splitlines()
    terms = QUERIES.get(path.name, [])
    printed = set()
    for term in terms:
        hits = [i for i, line in enumerate(lines) if re.search(r'\b' + re.escape(term) + r'\b', line)]
        if not hits:
            print(f'  {term}: kaynakta gecmiyor')
            continue
        print(f'  {term}: {len(hits)} eslesme')
        # Surround first real occurrence with 5 lines, but avoid emitting duplicate line groups.
        idx = hits[-1] if term == 'RAW_DIR' else hits[0]
        for i in range(max(0, idx-4), min(len(lines), idx+8)):
            if i not in printed:
                print(f'  {i+1:>4}: {lines[i]}')
                printed.add(i)


def main():
    for path in (COUNTS, FEATURES):
        if not path.is_file():
            raise SystemExit(f'Eksik V6 veri dosyasi: {path.relative_to(ROOT)}')
    counts = pd.read_csv(COUNTS, dtype={'topic_id': str})
    features = pd.read_csv(FEATURES, dtype={'topic_id': str})
    required_c = {'topic_id', 'year', 'publication_count'}
    required_f = required_c | {'growth_1y_pct', 'growth_2y_pct', 'growth_3y_pct', 'growth_acceleration', 'growth_stability', 'citation_sample_size', 'citation_velocity_1y', 'citation_velocity_median', 'early_citation_mean'}
    if required_c - set(counts.columns) or required_f - set(features.columns):
        raise SystemExit('Gerekli sutunlar eksik; kaynak dosyalari incelenmeli.')
    counts['year'] = pd.to_numeric(counts['year'], errors='raise').astype(int)
    features['year'] = pd.to_numeric(features['year'], errors='raise').astype(int)
    if counts.duplicated(['topic_id','year']).any() or features.duplicated(['topic_id','year']).any():
        raise SystemExit('Tekrarli topic_id/year var; kiyas guvenilir degil.')
    check_publication_parity(counts, features)
    for path in SOURCE_FILES:
        print_source_excerpt(path)
    print('\n=== DURUM ===')
    print('Salt okunur kontrol tamamlandi; API, dashboard, model ve CSV dosyalari DEGISTIRILMEDI.')
    print('Bu raporla yeni bir OpenAlex Topic icin 11 ozelligi V6 ile ayni bicimde hesaplayacagiz.')
    print('OpenAlex Keyword, V6 primary_topic modeliyle ayni veri birimi degildir.')


if __name__ == '__main__':
    main()
