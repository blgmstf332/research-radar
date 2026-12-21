"""ResearchRadar: honest 2024 -> 2025 holdout test for V6 Topic and V8 Keyword.

Run from the project root (needs the local data/processed CSVs):
    python -m src.ml.evaluate_2025_holdout

What it does
- Builds the 2024-feature / 2025-outcome test set (1,497 V6 topics, 331 V8 keywords).
- Re-creates each model's recipe IN MEMORY, trained only on labels that were
  known before 2025 (V6: feature years 2020-2023, V8: 2016-2023 development
  keywords). The saved joblib files are NOT used for scoring because both were
  trained with 2024 -> 2025 labels (that would be leakage).
- Compares with simple baselines (majority class, random, trend rules) and with
  a few "V9" candidates. Candidates are ranked ONLY on earlier years
  (V6: 2022-2023, V8: 2021-2023); 2025 is reported once, never used to choose.
- Writes CSVs to data/processed/eval_2025/. No model, CSV, DB or API file is
  modified, nothing is saved as a model.

Scores are rankings, not calibrated probabilities. 2025 was already inspected
during earlier V8 work, so this is a retrospective test, not a blind future one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from threadpoolctl import threadpool_limits

from src.ml import researchradar_v8 as v8
from src.ml import train_v6_experts as v6

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/eval_2025"
V6_TARGET = v6.TARGET
V6_EXTRA = ["trend_log_slope", "trend_log_residual", "trend_positive_fraction",
            "peak_gap_pct", "recent_vs_prior_pct"]
SEED = 42


def _rank(a) -> np.ndarray:
    return pd.Series(np.asarray(a, float)).rank(pct=True).to_numpy()


def summarize(y, score, pred=None) -> dict:
    y = np.asarray(y, int)
    score = np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    out = dict(n=len(y), positives=int(y.sum()), prevalence=float(y.mean()),
               ap=float(average_precision_score(y, score)),
               p_at_20=float(y[order[:20]].mean()), p_at_50=float(y[order[:50]].mean()))
    if pred is not None:
        pred = np.asarray(pred, int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        out.update(accuracy=accuracy_score(y, pred),
                   precision=precision_score(y, pred, zero_division=0),
                   recall=recall_score(y, pred, zero_division=0),
                   macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                   predicted_pos=int(pred.sum()), TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))
    return out


def random_baseline(y, k, repeats=1000) -> dict:
    y = np.asarray(y, int)
    rng = np.random.default_rng(0)
    runs = []
    for _ in range(repeats):
        s = rng.random(len(y))
        pred = np.zeros(len(y), int)
        pred[np.argsort(-s)[:k]] = 1
        runs.append(summarize(y, s, pred))
    return pd.DataFrame(runs).mean(numeric_only=True).to_dict()


# ----------------------------------------------------------------- V6 Topic
def v6_frame() -> pd.DataFrame:
    src = pd.read_csv(v6.INFERENCE_PATH, dtype={"topic_id": str}).sort_values(["topic_id", "year"])
    v6.check_unique(src, "V6 kaynak")
    g = src.groupby("topic_id").publication_count
    c = src.publication_count.astype(float)
    p1, p2, p3 = g.shift(1), g.shift(2), g.shift(3)
    log = np.log1p(np.column_stack([p3, p2, p1, c]))
    x = np.arange(4) - 1.5
    slope = log @ x / 5.0
    src["trend_log_slope"] = slope
    src["trend_log_residual"] = np.sqrt(np.mean((log - log.mean(1)[:, None] - slope[:, None] * x) ** 2, 1))
    src["trend_positive_fraction"] = np.mean(np.diff(log, axis=1) > 0, 1)
    peak = pd.concat([c, p1, p2], axis=1).max(1)
    src["peak_gap_pct"] = 100 * (c - peak) / peak.replace(0, np.nan)
    src["recent_vs_prior_pct"] = 100 * ((c + p1) / 2 - (p2 + p3) / 2) / ((p2 + p3) / 2 + 1)
    src["next_count"] = g.shift(-1)  # target only, never a feature

    def label(year: int) -> pd.DataFrame:
        # Same rule as train_v6_experts_2024_candidate.build_2024_labels, per year.
        d = src[src.year == year].copy()
        d["domain_growth_percentile"] = d.groupby("domain").growth_1y_pct.rank(pct=True, method="average")
        cols = v6.FEATURE_COLUMNS + V6_EXTRA
        d[cols] = d[cols].replace([np.inf, -np.inf], np.nan)
        d["future_growth"] = (d.next_count - d.publication_count) / d.publication_count.where(d.publication_count > 0) * 100
        d["domain_median"] = d.groupby("domain").future_growth.transform("median")
        d = d.dropna(subset=cols + ["future_growth", "domain_median"]).copy()
        d[V6_TARGET] = ((d.future_growth > 0) & (d.future_growth >= d.domain_median + 5)).astype(int)
        return d

    return pd.concat([label(y) for y in range(2020, 2025)], ignore_index=True)


def _experts(train, cols, factory):
    models = {}
    for name, mask in (("declining", train.growth_3y_pct < 0), ("other", train.growth_3y_pct >= 0)):
        m = factory()
        m.fit(train.loc[mask, cols], train.loc[mask, V6_TARGET])
        models[name] = m
    return models


def _expert_scores(models, val, cols):
    scores = np.empty(len(val))
    down = (val.growth_3y_pct < 0).to_numpy()
    for name, mask in (("declining", down), ("other", ~down)):
        if mask.any():
            scores[mask] = models[name].predict_proba(val.loc[mask, cols])[:, 1]
    return scores


def evaluate_v6(rows: pd.DataFrame) -> pd.DataFrame:
    base_cols = v6.FEATURE_COLUMNS
    all_cols = base_cols + V6_EXTRA
    reg_rf = lambda: RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10, max_features=.7,
                                            class_weight="balanced", random_state=SEED, n_jobs=-1)
    et = lambda: ExtraTreesClassifier(n_estimators=300, max_depth=8, min_samples_leaf=10, max_features=.7,
                                      class_weight="balanced", random_state=SEED, n_jobs=-1)
    models = {
        "V6 (orijinal tarif)": (base_cols, v6.make_model),
        "V9a: V6 + trend ozellikleri": (all_cols, v6.make_model),
        "V9b: duzenlenmis RF + trend": (all_cols, reg_rf),
        "V9c: Extra Trees + trend": (all_cols, et),
    }
    results = []
    for year in (2022, 2023, 2024):
        train = rows[rows.year < year].reset_index(drop=True)
        val = rows[rows.year == year].reset_index(drop=True)
        if train.year.max() >= year:
            raise AssertionError("Gelecekten egitim verisi kullanildi.")
        y = val[V6_TARGET].to_numpy(int)
        period = "TEST_2025" if year == 2024 else f"gelistirme_{year + 1}"
        scores = {}
        for name, (cols, factory) in models.items():
            s = _expert_scores(_experts(train, cols, factory), val, cols)
            scores[name] = s
            results.append(dict(model="V6 Topic", period=period, method=name, **summarize(y, s, s >= v6.THRESHOLD)))
        mix = (_rank(scores["V6 (orijinal tarif)"]) + _rank(val.growth_3y_pct)) / 2
        results.append(dict(model="V6 Topic", period=period, method="V9d: V6 + 3y buyume sira ort.", **summarize(y, mix)))
        g1 = val.growth_1y_pct
        trend_pred = ((g1 > 0) & (g1 >= val.groupby("domain").growth_1y_pct.transform("median") + 5)).astype(int)
        results.append(dict(model="V6 Topic", period=period, method="Baseline: gecen yilin kazanani",
                            **summarize(y, val.domain_growth_percentile, trend_pred)))
        results.append(dict(model="V6 Topic", period=period, method="Baseline: trend egimi", **summarize(y, val.trend_log_slope)))
        results.append(dict(model="V6 Topic", period=period, method="Baseline: 3y buyume sirasi", **summarize(y, val.growth_3y_pct)))
        results.append(dict(model="V6 Topic", period=period, method="Baseline: cogunluk (hepsi 0)",
                            **summarize(y, np.zeros(len(y)), np.zeros(len(y), int))))
        results.append(dict(model="V6 Topic", period=period, method="Baseline: rastgele",
                            **random_baseline(y, int(trend_pred.sum()))))
        if year == 2024:
            grew = (val.next_count > val.publication_count).astype(int)
            results.append(dict(model="V6 Topic", period="bilgi_2025_artti_mi", method="Herkese 'artacak' de",
                                **summarize(grew, np.ones(len(y)), np.ones(len(y), int))))
    return pd.DataFrame(results)


# --------------------------------------------------------------- V8 Keyword
def evaluate_v8() -> pd.DataFrame:
    data, _ = v8.dataset()
    methods = v8.specs()
    methods["et_publication_only"] = (list(v8.ALL_FEATURES[:7]) + v8.EXTRA[:5], lambda: ExtraTreesClassifier(
        n_estimators=300, max_depth=7, min_samples_leaf=10, max_features=.8, random_state=SEED, n_jobs=2))
    methods["et_balanced"] = (v8.FEATURES, lambda: ExtraTreesClassifier(
        n_estimators=300, max_depth=7, min_samples_leaf=10, max_features=.8, class_weight="balanced",
        random_state=SEED, n_jobs=2))
    names = ["extra_trees", "rf_same_target", "et_publication_only", "et_balanced", "logistic", "hist_gradient"]
    dev = data[~data.keyword_id.map(v8.heldout)]
    ext = data[data.keyword_id.map(v8.heldout)]
    threshold = float(v8.joblib.load(v8.MODEL)["threshold"])  # chosen on 2021-23 OOF, not on 2025

    def score_all(train, val):
        s = {}
        for n in names:
            m, cols = v8.fit(n, train, methods)
            s[n] = v8.scores(m, cols, val)
        s["trend_rule"] = v8.heuristic(val)
        s["V9: ET + trend sira ort."] = (_rank(s["extra_trees"]) + _rank(s["trend_rule"])) / 2
        s["V9: ET + RF + trend"] = (_rank(s["extra_trees"]) + _rank(s["rf_same_target"]) + _rank(s["trend_rule"])) / 3
        return s

    results = []
    with threadpool_limits(limits=2):
        for year in (2021, 2022, 2023):
            val = dev[dev.year == year]
            for n, s in score_all(dev[dev.year < year], val).items():
                results.append(dict(model="V8 Keyword", period=f"gelistirme_{year + 1}", method=n, **summarize(val[v8.TARGET], s)))
        train = dev[dev.year < 2024]
        for period, val in (("TEST_2025_bilinen_256", dev[dev.year == 2024]), ("TEST_2025_ayrilmis_75", ext[ext.year == 2024])):
            y = val[v8.TARGET].to_numpy(int)
            s_all = score_all(train, val)
            k = int((s_all["extra_trees"] >= threshold).sum())
            for n, s in s_all.items():
                pred = s >= threshold if n == "extra_trees" else None
                if n == "trend_rule":
                    pred = np.zeros(len(y), int)
                    pred[np.argsort(-s, kind="stable")[:k]] = 1  # same number of picks as V8
                results.append(dict(model="V8 Keyword", period=period, method=n, **summarize(y, s, pred)))
            results.append(dict(model="V8 Keyword", period=period, method="Baseline: cogunluk (hepsi 1)",
                                **summarize(y, np.ones(len(y)), np.ones(len(y), int))))
            results.append(dict(model="V8 Keyword", period=period, method="Baseline: rastgele", **random_baseline(y, k)))
    return pd.DataFrame(results)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r6 = evaluate_v6(v6_frame())
    r8 = evaluate_v8()
    res = pd.concat([r6, r8], ignore_index=True)
    res.to_csv(OUT / "evaluation_2025_all.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    cols = ["method", "n", "positives", "accuracy", "precision", "recall", "macro_f1", "ap", "p_at_20"]
    for model, part in res.groupby("model", sort=False):
        dev = part[part.period.str.startswith("gelistirme")]
        print(f"\n=== {model}: gelistirme yillari ortalamasi (secim yalnizca buna gore) ===")
        print(dev.groupby("method")[["ap", "p_at_20"]].mean().sort_values("ap", ascending=False).round(3).to_string())
        for period, p in part[~part.period.str.startswith("gelistirme")].groupby("period", sort=False):
            print(f"\n=== {model}: {period} ===")
            print(p[[c for c in cols if c in p]].round(3).to_string(index=False))
    print("\nModel dosyasi, CSV, veritabani ve API degistirilmedi. Skorlar kalibre olasilik degildir.")


if __name__ == "__main__":
    main()
