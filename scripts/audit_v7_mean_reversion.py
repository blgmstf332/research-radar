"""ResearchRadar V7 diagnostic. Place in project root and run with project Python.
Read-only inputs, temporary models, new reports only. No OpenAlex requests.
"""

# Run this script from the repository root.
from pathlib import Path as _RRPath
import sys as _rr_sys
_rr_root = _RRPath(__file__).resolve().parents[1]
if _RRPath.cwd().resolve() != _rr_root:
    raise SystemExit("Run from ResearchRadar root.")
_rr_sys.path.insert(0, str(_rr_root))

from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
YEARS = (2021, 2022, 2023, 2024)
GROWTH_BANDS = ('<= -50', '(-50, -20]', '(-20, 0)', '[0, 20)', '[20, 50)', '>= 50')
MODELS = {'V7_RF': ('v7_score', 'v7_decision'),
          'Reversion_rule': ('reversion_rank', 'reversion_decision'),
          'Growth_only_LR': ('lr_score', 'lr_decision')}


def growth_band(g):
    g = np.asarray(g, dtype=float)
    if not np.isfinite(g).all():
        raise ValueError('Non-finite growth')
    return np.select([g <= -50, g <= -20, g < 0, g < 20, g < 50],
                     GROWTH_BANDS[:-1], default=GROWTH_BANDS[-1])


def safe_div(a, b):
    return float(a / b) if b else np.nan


def rolling_predictions(data, features):
    data = data.copy()
    required = set(features) | {'keyword_id','keyword_name','sampling_band','year',
                                'target_strong_growth','future_growth_pct','publication_count'}
    if required - set(data.columns):
        raise ValueError(f'Missing columns: {required - set(data.columns)}')
    if data.duplicated(['keyword_id', 'year']).any():
        raise ValueError('Duplicate keyword-year')
    if not np.isfinite(data[list(set(features) | {'future_growth_pct','target_strong_growth'})].to_numpy(float)).all():
        raise ValueError('Non-finite model inputs or labels')
    if not set(data.target_strong_growth.unique()).issubset({0, 1}):
        raise ValueError('Invalid binary target')
    out, fits = [], []
    # Preserve build_dataset order to match the original V7 experiment.
    for year in YEARS:
        train = data.loc[data.year < year]
        val = data.loc[data.year == year].copy()
        if len(train) == 0 or len(val) == 0 or train.target_strong_growth.nunique() != 2:
            raise ValueError(f'Insufficient training/validation data for {year}')
        # Exact V7 hyperparameters; temporary models, never serialized.
        rf = RandomForestClassifier(n_estimators=250, min_samples_leaf=4,
              max_features=.8, class_weight='balanced', random_state=42, n_jobs=-1)
        rf.fit(train[features], train.target_strong_growth.astype(int))
        lr = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', random_state=42))
        lr.fit(train[['growth_1y_pct']], train.target_strong_growth.astype(int))
        p = val[['keyword_id','keyword_name','sampling_band','year',*features,
                 'target_strong_growth','future_growth_pct']].copy()
        p['v7_score'] = rf.predict_proba(val[features])[:, list(rf.classes_).index(1)]
        p['v7_decision'] = (p.v7_score >= .5).astype(int)
        p['reversion_rank'] = -p.growth_1y_pct  # ranking only, NOT probability
        p['reversion_decision'] = (p.growth_1y_pct < 0).astype(int)
        p['lr_score'] = lr.predict_proba(val[['growth_1y_pct']])[:, list(lr.classes_).index(1)]
        p['lr_decision'] = (p.lr_score >= .5).astype(int)
        p['growth_band'] = growth_band(p.growth_1y_pct)
        p['volume_band'] = pd.cut(p.publication_count, [0,50,100,500,np.inf], right=False,
                                  labels=['<50','50-99','100-499','500+']).astype(str)
        p['period'] = 'rolling_2021_2023' if year < 2024 else 'inspected_2024_holdout'
        out.append(p)
        fits.append({'feature_year':year,'outcome_year':year+1,'train_n':len(train),'test_n':len(val),
                     'lr_growth_coefficient_standardized':float(lr.named_steps['logisticregression'].coef_[0,0])})
        print(f'{year} -> {year+1}: train={len(train)}, test={len(val)}, '
              f'LR growth coefficient={fits[-1]["lr_growth_coefficient_standardized"]:.4f}', flush=True)
    return pd.concat(out, ignore_index=True), pd.DataFrame(fits)


def metrics(d, score_col, decision_col):
    y = d.target_strong_growth.to_numpy(int)
    s = d[score_col].to_numpy(float)
    pred = d[decision_col].to_numpy(int)
    n = len(y)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    actual = tp + fn
    return dict(n=n, unique_keywords=d.keyword_id.nunique(), actual_positive=actual,
                predicted_positive=tp+fp, tp=tp, fp=fp, tn=tn, fn=fn,
                actual_positive_rate=safe_div(actual,n), predicted_positive_rate=safe_div(tp+fp,n),
                precision=safe_div(tp,tp+fp), recall=safe_div(tp,tp+fn),
                false_positive_rate=safe_div(fp,fp+tn),
                macro_f1=(safe_div(2*tp,2*tp+fp+fn)+safe_div(2*tn,2*tn+fp+fn))/2,
                average_precision=float(average_precision_score(y,s)) if len(np.unique(y)) == 2 else np.nan,
                roc_auc=float(roc_auc_score(y,s)) if len(np.unique(y)) == 2 else np.nan,
                mean_score=float(s.mean()) if n and score_col != 'reversion_rank' else np.nan,
                mean_future_growth_pct=float(d.future_growth_pct.mean()) if n else np.nan,
                median_future_growth_pct=float(d.future_growth_pct.median()) if n else np.nan,
                small_sample=n<30)


def metric_rows(d, period, group_type, group):
    return [dict(period=period, group_type=group_type, group=group, method=m,
                 **metrics(d, *cols)) for m, cols in MODELS.items()]


def summarize(p):
    rows=[]
    periods = [('rolling_2021_2023', p[p.year.between(2021,2023)]),
               *[(str(y),p[p.year.eq(y)]) for y in (2021,2022,2023)],
               ('inspected_2024_holdout',p[p.year.eq(2024)])]
    for period,d in periods:
        rows += metric_rows(d,period,'all','all')
        for band in GROWTH_BANDS:
            rows += metric_rows(d[d.growth_band.eq(band)],period,'growth_band',band)
        for label,mask in [('negative',d.growth_1y_pct.lt(0)),('nonnegative',d.growth_1y_pct.ge(0))]:
            rows += metric_rows(d[mask],period,'growth_sign',label)
        for volume in ('<50','50-99','100-499','500+'):
            for sign,mask in [('negative',d.growth_1y_pct.lt(0)),('nonnegative',d.growth_1y_pct.ge(0))]:
                rows += metric_rows(d[d.volume_band.eq(volume)&mask],period,'volume_x_sign',volume+' / '+sign)
    return pd.DataFrame(rows)


def comparable_cases(p):
    # Predeclared diagnostic cohort, not model tuning or a personalized probability.
    rows=[]
    for period,d in [('rolling_2021_2023',p[p.year.between(2021,2023)]),
                     ('inspected_2024_holdout',p[p.year.eq(2024)])]:
        masks={'all_high_score':d.v7_score.ge(.8),
               'negative_high_score':d.growth_1y_pct.lt(0)&d.v7_score.ge(.8),
               'minus50_to_minus20_high_score':d.growth_band.eq('(-50, -20]')&d.v7_score.ge(.8),
               'electrical_like':d.growth_band.eq('(-50, -20]')&d.publication_count.between(20,49)&d.v7_score.ge(.8)}
        for label,mask in masks.items():
            x=d[mask]
            rows.append(dict(period=period,cohort=label,**metrics(x,'v7_score','v7_decision')))
    return pd.DataFrame(rows)


def main():
    from src.ml.keyword_v7_citations_compare import build_dataset, ALL_FEATURES
    print('=== V7 MEAN REVERSION AUDIT ===', flush=True)
    print('2021-2023 chronological rolling test; 2024 previously inspected, separate. No deployment changes.')
    data=build_dataset()
    p, fits=rolling_predictions(data,list(ALL_FEATURES))
    report=summarize(p)
    similar=comparable_cases(p)
    output=ROOT/'data'/'processed'/('v7_mean_reversion_audit_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    for name,frame in [('predictions',p),('metrics',report),('similar_cases',similar),('training_folds',fits)]:
        frame.to_csv(output/(name+'.csv'),index=False,encoding='utf-8-sig')
    cols=['group','method','n','actual_positive_rate','predicted_positive_rate','precision','recall','false_positive_rate','average_precision','mean_score']
    print('\n=== MAIN TEST: 2021-2023 (rates 0-1; NaN undefined) ===')
    main=report[report.period.eq('rolling_2021_2023')]
    print(main[main.group_type.eq('all')][cols].round(4).to_string(index=False))
    print('\n=== V7 BY PREVIOUS GROWTH ===')
    print(main[main.group_type.isin(['growth_band','growth_sign'])&main.method.eq('V7_RF')][cols].round(4).to_string(index=False))
    print('\n=== HIGH SCORE AND ELECTRICAL-LIKE COHORTS ===')
    print(similar[['period','cohort','n','unique_keywords','actual_positive_rate','mean_future_growth_pct','mean_score','small_sample']].round(4).to_string(index=False))
    print('\n=== YEARLY PERFORMANCE (2024 is not an untouched holdout) ===')
    print(report[report.group_type.eq('all')][['period',*cols[1:]]].round(4).to_string(index=False))
    print('\nLimitations: repeated keywords; selected universe; retrospective OpenAlex; prior inspected 2024; no calibration claim. Small n<30 is descriptive caution only.')
    print('Reversion_rule: predict positive when prior growth <0; rank by minus growth. Growth_only_LR: learned from prior years only. RF scores are not calibrated probabilities.')
    print('Reports:',output)
    print('Existing models, data, API, frontend unchanged.')

if __name__=='__main__':
    main()
