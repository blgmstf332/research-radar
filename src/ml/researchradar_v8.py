"""ResearchRadar final V8: next-year meaningful publication breakout, not novelty/probability.
Offline training; new artifacts only. Historical validation is retrospective.
"""
from __future__ import annotations
import hashlib, json, math, os, platform, sys
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score, brier_score_loss
from threadpoolctl import threadpool_limits
from src.ml.keyword_ml_pilot_v1 import read_source, features_and_targets
from src.ml.keyword_v7_citations_compare import build_dataset, ALL_FEATURES, CITATION_FEATURES
from src.ml.keyword_v7_finalize_2026 import read_inference_rows, read_saved_citations

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/processed/v8_final'
MODEL=ROOT/'models/v8_keyword_final.joblib'
TARGET='breakout'
RULE='Next-year count >= max(current, previous 2 years) + max(5, ceil(0.10 * that maximum))'
EXTRA=['peak_gap_pct','trend_log_slope','trend_log_residual','trend_positive_fraction','recent_vs_prior_pct','citation_mean_median_gap','citation_coverage','early_to_next_citation_ratio']
FEATURES=list(ALL_FEATURES)+EXTRA
SEED=42

def required_count(peak):
    return peak + np.maximum(5,np.ceil(.10*peak))

def enrich(raw):
    """Only t and earlier in features. Future counts exclusively in targets."""
    d=raw.sort_values(['keyword_id','year']).copy()
    g=d.groupby('keyword_id',sort=False).publication_count
    c=d.publication_count.astype(float); p1=g.shift(1); p2=g.shift(2); p3=g.shift(3)
    peak=pd.concat([c,p1,p2],axis=1).max(axis=1,skipna=False)
    d['prior_peak']=peak; d['required_next_count']=required_count(peak)
    d['previous_count']=p1
    d['peak_gap_pct']=100*(c-peak)/peak.replace(0,np.nan)
    log=np.log1p(np.column_stack([p3,p2,p1,c])); x=np.arange(4)-1.5
    slope=log@x/5.; d['trend_log_slope']=slope
    d['trend_log_residual']=np.sqrt(np.mean((log-log.mean(axis=1)[:,None]-slope[:,None]*x)**2,axis=1))
    d['trend_positive_fraction']=np.mean(np.diff(log,axis=1)>0,axis=1)
    prev=(p2+p3)/2; d['recent_vs_prior_pct']=100*((c+p1)/2-prev)/(prev+1)
    d['next_count']=g.shift(-1); d['second_count']=g.shift(-2)
    d[TARGET]=np.where(d.next_count.notna() & peak.notna(),(d.next_count>=d.required_next_count).astype(int),np.nan)
    # A distinct retrospective persistence outcome; not an inference input.
    d['persistent']=np.where(d.second_count.notna() & d[TARGET].notna(),((d[TARGET]==1)&(d.second_count>=d.next_count)).astype(int),np.nan)
    return d

def add_cite(d):
    d=d.copy()
    d['citation_mean_median_gap']=np.log1p(d.citation_velocity_1y)-np.log1p(d.citation_velocity_median)
    d['citation_coverage']=d.citation_sample_size/np.minimum(d.previous_count,80).clip(lower=1)
    d['early_to_next_citation_ratio']=np.log1p(d.early_citation_mean)-np.log1p(d.citation_velocity_1y)
    if not np.isfinite(d[FEATURES].to_numpy(float)).all(): raise ValueError('V8 feature values invalid')
    return d

def attach(d,raw):
    e=enrich(raw)
    cols=['keyword_id','year','prior_peak','required_next_count','previous_count','next_count','second_count',TARGET,'persistent',*EXTRA[:5]]
    return add_cite(d.merge(e[cols],on=['keyword_id','year'],validate='one_to_one'))

def dynamic_frame(counts,citations,slug):
    if sorted(counts)!=list(range(2016,2026)) or any(not np.isfinite(v) or v<0 or int(v)!=v for v in counts.values()): raise ValueError('Invalid historical counts')
    raw=pd.DataFrame([{'keyword_id':slug,'keyword_name':slug,'sampling_band':'external','year':y,'publication_count':counts[y]} for y in sorted(counts)])
    row=features_and_targets(raw).query('year==2025').copy()
    if counts[2025]<20 or not np.isfinite(row[list(ALL_FEATURES[:7])].to_numpy(float)).all(): raise ValueError('Yeterli geçmiş yayın verisi yok (en az 20 güncel yayın ve geçerli geçmiş büyüme).')
    for k in CITATION_FEATURES: row[k]=float(citations[k])
    if row.citation_sample_size.iloc[0]<1 or (row[CITATION_FEATURES]<0).any().any(): raise ValueError('Atıf örneklemi geçersiz')
    return attach(row,raw)

def dataset():
    raw=read_source(); d=attach(build_dataset(),raw)
    pub=read_inference_rows(); cite=read_saved_citations()
    if set(zip(pub.keyword_id,pub.year))!=set(zip(cite.keyword_id,cite.year)): raise ValueError('2025 citation rows incomplete; no network requests made')
    inf=pub.merge(cite[['keyword_id','year','publication_count',*CITATION_FEATURES]],on=['keyword_id','year'],validate='one_to_one',suffixes=('','_cite'))
    if not (inf.publication_count==inf.publication_count_cite).all(): raise ValueError('2025 counts inconsistent')
    if (inf[CITATION_FEATURES]<0).any().any() or (inf.citation_sample_size<1).any(): raise ValueError('2025 citation metrics invalid')
    inf=attach(inf,raw)
    if d[TARGET].isna().any() or not inf[TARGET].isna().all(): raise ValueError('Target timeline invalid')
    return d,inf

def heldout(k): return int(hashlib.sha256(('rr8-fixed-split|'+str(k)).encode()).hexdigest()[:8],16)%5==0

def specs():
    out={
      'old_v7':(ALL_FEATURES,lambda:RandomForestClassifier(n_estimators=250,min_samples_leaf=4,max_features=.8,class_weight='balanced',random_state=SEED,n_jobs=2)),
      'rf_same_target':(ALL_FEATURES,lambda:RandomForestClassifier(n_estimators=250,min_samples_leaf=4,max_features=.8,class_weight='balanced',random_state=SEED,n_jobs=2)),
      'rf_publication_only':(list(ALL_FEATURES[:7])+EXTRA[:5],lambda:RandomForestClassifier(n_estimators=300,max_depth=6,min_samples_leaf=12,max_features=.7,random_state=SEED,n_jobs=2)),
      'rf_regularized':(FEATURES,lambda:RandomForestClassifier(n_estimators=300,max_depth=6,min_samples_leaf=12,max_features=.7,random_state=SEED,n_jobs=2)),
      'extra_trees':(FEATURES,lambda:ExtraTreesClassifier(n_estimators=300,max_depth=7,min_samples_leaf=10,max_features=.8,random_state=SEED,n_jobs=2)),
      'logistic':(FEATURES,lambda:make_pipeline(StandardScaler(),LogisticRegression(C=.15,max_iter=2000,random_state=SEED))),
      'hist_gradient':(FEATURES,lambda:HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=25,l2_regularization=5,learning_rate=.05,early_stopping=False,random_state=SEED)),
    }
    try:
        from lightgbm import LGBMClassifier
    except (ImportError,OSError): print('LightGBM unavailable; sklearn alternatives retained.',flush=True)
    else: out['lightgbm']=(FEATURES,lambda:LGBMClassifier(n_estimators=120,num_leaves=9,max_depth=4,min_child_samples=25,learning_rate=.04,reg_lambda=5,verbosity=-1,random_state=SEED,n_jobs=2))
    return out

def fit(name,tr,methods):
    cols,factory=methods[name]; target='target_strong_growth' if name=='old_v7' else TARGET
    y=tr[target].astype(int)
    if y.nunique()!=2: raise ValueError(f'{name}: single training class')
    m=factory(); m.fit(tr[cols],y); return m,list(cols)

def scores(m,cols,d):
    p=np.asarray(m.predict_proba(d[cols])[:,list(m.classes_).index(1)],float)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any(): raise ValueError('Invalid scores')
    return p

def heuristic(d):
    # Fixed, transparent trend baseline, scale-free, no future info.
    return d.trend_log_slope.to_numpy()+d.peak_gap_pct.to_numpy()/100

def metrics(d,p,threshold=None,k=20):
    y=d[TARGET].to_numpy(int); p=np.asarray(p); order=np.argsort(-p,kind='stable'); sel=order[:min(k,len(y))]
    result=dict(n=len(y),positives=int(y.sum()),prevalence=float(y.mean()),ap=float(average_precision_score(y,p)) if y.sum() else 0.,auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,p20=float(y[sel].mean()),top_n=len(sel),top_declining_false=int(((y[sel]==0)&(d.growth_1y_pct.to_numpy()[sel]<=-20)).sum()))
    if threshold is not None:
        pred=p>=threshold; neg=y==0; decline=(d.growth_1y_pct.to_numpy()<=-20)&neg
        result.update(threshold=float(threshold),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),fpr=float(pred[neg].mean()) if neg.any() else None,decline_fpr=float(pred[decline].mean()) if decline.any() else None,decline_neg_n=int(decline.sum()),predicted=int(pred.sum()),brier=float(brier_score_loss(y,p)))
    return result

def choose_threshold(d,p):
    # OOF only. Max precision subject to at least 30% recall and 20 predicted positives.
    choices=[]
    for t in np.unique(np.r_[np.linspace(.05,.95,91),.5]):
        m=metrics(d,p,t)
        if m['recall']>=.30 and m['predicted']>=20: choices.append((m['precision'],m['macro_f1'],float(t)))
    return max(choices)[2] if choices else .5

def evaluate(d,methods):
    dev=d.loc[~d.keyword_id.map(heldout)].copy(); ext=d.loc[d.keyword_id.map(heldout)].copy()
    oof=[]; report=[]
    names=list(methods)+['trend_rule','reversion_rule']
    for y in [2021,2022,2023]:
        tr=dev[dev.year<y]; va=dev[dev.year==y].copy()
        if len(tr)<80 or len(va)<30 or va[TARGET].nunique()!=2: raise ValueError(f'Insufficient development data {y}')
        for n in names:
            if n=='trend_rule': p=heuristic(va)
            elif n=='reversion_rule': p=-va.growth_1y_pct.to_numpy()
            else: m,c=fit(n,tr,methods); p=scores(m,c,va)
            report.append(dict(period=f'dev_{y}',method=n,**metrics(va,p)))
            t=va[['keyword_id','year',TARGET,'persistent','growth_1y_pct','publication_count','next_count']].copy();t['method']=n;t['score']=p;oof.append(t)
        print(f'Development {y}: train={len(tr)} test={len(va)}',flush=True)
    oof=pd.concat(oof,ignore_index=True)
    avg=pd.DataFrame(report).groupby('method')[['ap','p20']].mean()
    candidates=[n for n in methods if n!='old_v7']; winner=max(candidates,key=lambda n:(avg.loc[n,'ap'],avg.loc[n,'p20'],n))
    print('Selected on 2021-23 only:',winner,flush=True)
    thresholds={n:choose_threshold(oof[oof.method==n],oof.loc[oof.method==n,'score'].to_numpy()) for n in methods}
    tr=dev[dev.year<2024]; testparts={'2024_seen_catalog':dev[dev.year==2024].copy(),'2024_heldout_keyword':ext[ext.year==2024].copy()}
    evaluations={}; details=[]
    for period,va in testparts.items():
        if len(va)<25 or va[TARGET].nunique()!=2: raise ValueError(f'Insufficient retrospective test {period}')
        evaluations[period]={}
        for n in [winner,'old_v7','rf_same_target','trend_rule','reversion_rule']:
            if n in evaluations[period]: continue
            if n=='trend_rule':p=heuristic(va)
            elif n=='reversion_rule':p=-va.growth_1y_pct.to_numpy()
            else:m,c=fit(n,tr,methods);p=scores(m,c,va)
            met=metrics(va,p,thresholds.get(n));evaluations[period][n]=met;report.append(dict(period=period,method=n,**met))
            t=va[['keyword_id','year',TARGET,'growth_1y_pct','publication_count','next_count']].copy();t['period']=period;t['method']=n;t['score']=p;details.append(t)
    # Gate fixed before reading results. Compare same endpoint; no guarantee of better future performance.
    checks={}
    for period,ev in evaluations.items():
        w=ev[winner]; old=ev['old_v7']; naive=max(ev['trend_rule']['ap'],ev['reversion_rule']['ap'],w['prevalence'])
        checks[period+'_ap']=w['ap']>=max(old['ap'],naive)+.01
        checks[period+'_top20']=w['p20']>=old['p20'] and w['p20']>=ev['trend_rule']['p20'] and w['p20']>=ev['reversion_rule']['p20']
        checks[period+'_precision_recall']=w['precision']>=old['precision'] and w['recall']>=.20 and w['predicted']>=5
        # Equal top-20 budget rather than forcing every negative-growth row to low score.
        checks[period+'_declining_false_top20']=w['top_declining_false']<=old['top_declining_false']
    checks['dev_ap']=avg.loc[winner,'ap']>=max(avg.loc['old_v7','ap'],avg.loc['trend_rule','ap'],avg.loc['reversion_rule','ap'])+.01
    checks={k:bool(v) for k,v in checks.items()}
    # Observe subsequent persistence of predicted breakout candidates, no claims of learning persistence.
    ow=oof[oof.method==winner].copy(); ow=ow[ow.persistent.notna()]
    persistent=[]
    for period,part in ow.groupby('year'):
        top=part.sort_values('score',ascending=False).head(20)
        persistent.append(dict(year=int(period),n=len(top),breakout_rate=float(top[TARGET].mean()),two_year_persistence_rate=float(top.persistent.mean())))
    return winner,thresholds[winner],checks,pd.DataFrame(report),oof,pd.concat(details,ignore_index=True),evaluations,persistent,avg

def explanation(bundle,row):
    """Sampled interventional Shapley: exact telescoping sum for sampled paths, not exact TreeSHAP."""
    m=bundle['model'];cols=bundle['features'];x=row[cols].to_numpy(float)[0];bg=np.asarray(bundle['background'],float)
    rng=np.random.default_rng(42); n=len(cols); paths=64; arrays=[]; orders=[]
    for i in range(paths):
        order=rng.permutation(n); z=bg[i%len(bg)].copy(); seq=[z.copy()]
        for j in order: z[j]=x[j];seq.append(z.copy())
        arrays.extend(seq);orders.append(order)
    p=scores(m,cols,pd.DataFrame(arrays,columns=cols)).reshape(paths,n+1); phi=np.zeros(n)
    for i,order in enumerate(orders):phi[order]+=np.diff(p[i])/paths
    base=float(p[:,0].mean());score=float(scores(m,cols,row)[0]);
    if abs(base+phi.sum()-score)>1e-6:raise ValueError('V8 Shapley additivity mismatch')
    return dict(status='ok',method='Sampled interventional Shapley (64 paths)',positive_class=1,base_value=base,model_score=score,features=sorted([dict(feature=k,value=float(v),contribution=float(a)) for k,v,a in zip(cols,x,phi)],key=lambda q:-abs(q['contribution'])))

def train():
    OUT.mkdir(parents=True,exist_ok=True); run=OUT/datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f');run.mkdir()
    d,inf=dataset();methods=specs()
    print('V8 target:',RULE,'\nHistorical class rates:',d.groupby('year')[TARGET].agg(['size','mean']).to_string(),flush=True)
    with threadpool_limits(limits=2):
        winner,threshold,checks,report,oof,details,ev,persistence,avg=evaluate(d,methods)
        passed=all(checks.values())
        report.to_csv(run/'metrics.csv',index=False,encoding='utf-8-sig');oof.to_csv(run/'development_predictions.csv',index=False);details.to_csv(run/'retrospective_test_predictions.csv',index=False)
        meta=dict(target=RULE,selection='2021-23 development, fixed ID holdout; 2024 retrospective, NOT pristine',winner=winner,threshold=threshold,gate_passed=passed,checks=checks,retrospective=ev,persistence=persistence,versions={'python':platform.python_version(),'sklearn':__import__('sklearn').__version__,'pandas':pd.__version__,'numpy':np.__version__},limitations=['Selected keyword universe; retrospective OpenAlex indexing; repeated/overlapping publications; no field-normalized citation data; no radical novelty or causal claim; score not calibrated probability; no 2026 outcome.'])
        meta['input_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'data/samples/keyword_year_counts_v3_400.csv',ROOT/'data/processed/keyword_citation_features_v7.csv',ROOT/'data/processed/keyword_citation_features_v7_2025.csv']}
        subgroup=[]
        for (period,name),part in details.groupby(['period','method']):
            if name not in [winner,'old_v7']:continue
            for group,mask in [('declining_20_or_more',part.growth_1y_pct<=-20),('other',part.growth_1y_pct>-20),('low_volume_20_49',part.publication_count.between(20,49))]:
                sample=part[mask]
                if len(sample):subgroup.append(dict(period=period,method=name,group=group,**metrics(sample,sample.score.to_numpy(),ev[period][name]['threshold'])))
        pd.DataFrame(subgroup).to_csv(run/'subgroup_metrics.csv',index=False,encoding='utf-8-sig')
        print('\nDevelopment mean metrics:\n',avg.round(4).to_string());print('\n2024 retrospective:\n',report[report.period.str.startswith('2024')][['period','method','n','ap','p20','precision','recall','top_declining_false']].round(4).to_string(index=False));print('\nGATE:',json.dumps(checks,indent=2),'\nRESULT:', 'PASS' if passed else 'KEEP V7',flush=True)
        # Save experimental candidate even if gate fails; never activate on failure.
        m,cols=fit(winner,d,methods); bg=d[cols].sample(n=min(32,len(d)),random_state=SEED).to_numpy(float)
        bundle=dict(model=m,features=cols,background=bg,metadata=meta,threshold=threshold,feature_year=2025,prediction_year=2026)
        inf['model_score']=scores(m,cols,inf); inf.drop(columns=['next_count','second_count',TARGET,'persistent'],errors='ignore').to_csv(run/'predictions_2026.csv',index=False,encoding='utf-8-sig')
        explanation(bundle,inf.iloc[[0]]) # actual model check before saving
        joblib.dump(bundle,run/'candidate.joblib');meta['candidate_path']=str(run/'candidate.joblib')
        (run/'report.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('REPORT:',run,flush=True);return run,meta

if __name__=='__main__':train()
