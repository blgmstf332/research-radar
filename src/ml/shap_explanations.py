"""Read-only local TreeSHAP for the positive class of the actual fitted forest."""
from __future__ import annotations

import logging
from functools import lru_cache
import threading

import numpy as np

LOG = logging.getLogger(__name__)
_LOCK = threading.RLock()


def unavailable():
    return {'status': 'unavailable', 'reason': 'SHAP hesaplanamadı veya kayıtlı skor ile model girdileri eşleşmedi. Tahmin skoru değiştirilmedi.'}


@lru_cache(maxsize=6)
def _explainer(model):
    import shap
    # For sklearn forests, raw tree outputs are class-score outputs.
    # Path-dependent reference uses fitted tree node weights, not a new dataset.
    return shap.TreeExplainer(model, feature_perturbation='tree_path_dependent', model_output='raw')


def _python_tree_shap(model, frame, idx):
    """Exact path-dependent Shapley values for finite sklearn forest inputs.

    Each leaf contributes a product of known-path indicators and unknown-path
    branch weight fractions. Integrate the derivative of that product over
    t in [0,1] (the Shapley subset-weight identity). Gauss-Legendre quadrature
    integrates the polynomial exactly up to floating point error.
    """
    x = frame.to_numpy(dtype=np.float32)[0]
    n = len(x)
    nodes, weights = np.polynomial.legendre.leggauss((n + 1) // 2)
    nodes, weights = (nodes + 1) / 2, weights / 2
    base = 0.0
    vals = np.zeros(n, dtype=float)
    for estimator in model.estimators_:
        tree = estimator.tree_
        left, right = tree.children_left, tree.children_right
        f, threshold = tree.feature, tree.threshold
        cover = tree.weighted_n_node_samples
        q_rows, a_rows, leaf_values = [], [], []
        stack = [(0, np.ones(n), np.ones(n))]
        while stack:
            node, q, a = stack.pop()
            if left[node] == right[node]:
                counts = np.asarray(tree.value[node, 0], dtype=float)
                total = counts.sum()
                if total <= 0 or not np.isfinite(total):
                    raise ValueError('Invalid tree leaf value')
                q_rows.append(q)
                a_rows.append(a)
                leaf_values.append(counts[idx] / total)
                continue
            if cover[node] <= 0 or not np.isfinite(cover[node]):
                raise ValueError('Invalid tree node cover')
            j = f[node]
            hot = left[node] if float(x[j]) <= threshold[node] else right[node]
            for child in (left[node], right[node]):
                if cover[child] <= 0:
                    raise ValueError('Invalid tree branch cover')
                q2, a2 = q.copy(), a.copy()
                q2[j] *= cover[child] / cover[node]
                if child != hot:
                    a2[j] = 0.0
                stack.append((child, q2, a2))
        q, a = np.asarray(q_rows), np.asarray(a_rows)
        leaf = np.asarray(leaf_values)
        delta = a - q
        base += float(leaf @ np.prod(q, axis=1))
        for t, w in zip(nodes, weights):
            p = q + t * delta
            # All p > 0 for interior nodes and positive weighted branches.
            # Prefix/suffix products avoid division and numerical cancellation.
            pre = np.ones_like(p)
            post = np.ones_like(p)
            pre[:, 1:] = np.cumprod(p[:, :-1], axis=1)
            post[:, :-1] = np.cumprod(p[:, :0:-1], axis=1)[:, ::-1]
            vals += w * np.sum(leaf[:, None] * delta * pre * post, axis=0)
    return base / len(model.estimators_), vals / len(model.estimators_)


def explain(model, frame, expected_score, expert=None):
    """Return JSON-safe contributions only if their sum reconstructs the same score."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        if not isinstance(model, RandomForestClassifier) or len(frame) != 1:
            raise ValueError('Expected a fitted RandomForestClassifier and one row')
        names = list(frame.columns)
        if names != list(model.feature_names_in_) or not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError('Feature order or values mismatch')
        classes = list(model.classes_)
        if len(classes) != 2 or 1 not in classes:
            raise ValueError('Missing binary positive class')
        idx = classes.index(1)
        score = float(model.predict_proba(frame)[0, idx])
        if not np.isfinite(expected_score) or abs(score - float(expected_score)) > 1e-6:
            raise ValueError('Saved score does not match current model and feature vector')
        method = 'TreeSHAP / tree_path_dependent'
        try:
            with _LOCK:
                explainer = _explainer(model)
                raw = explainer.shap_values(frame, check_additivity=True)
                bases = np.asarray(explainer.expected_value, dtype=float)
            # SHAP >=0.45 returns (rows, features, outputs); older releases returned a list.
            if isinstance(raw, list):
                vals = np.asarray(raw[idx], dtype=float)[0]
            else:
                arr = np.asarray(raw, dtype=float)
                if arr.shape != (1, len(names), len(classes)):
                    raise ValueError(f'Unexpected SHAP shape: {arr.shape}')
                vals = arr[0, :, idx]
            if bases.shape != (len(classes),) or vals.shape != (len(names),):
                raise ValueError('SHAP base or feature shape mismatch')
            base = float(bases[idx])
        except (ImportError, OSError) as exc:
            LOG.warning('Native SHAP unavailable; using exact Python TreeSHAP: %s', exc)
            base, vals = _python_tree_shap(model, frame, idx)
            method = 'TreeSHAP / tree_path_dependent (Python fallback)'
        if not np.isfinite(base) or not np.isfinite(vals).all() or abs(base + float(vals.sum()) - score) > 1e-6:
            raise ValueError('SHAP additivity check failed')
        rows = [{'feature': name, 'value': float(frame.iloc[0][name]), 'contribution': float(val)}
                for name, val in zip(names, vals)]
        rows.sort(key=lambda r: abs(r['contribution']), reverse=True)
        return {'status': 'ok', 'method': method, 'positive_class': 1,
                'base_value': base, 'model_score': score, 'expert': expert, 'features': rows}
    except Exception:
        LOG.exception('SHAP explanation unavailable')
        return unavailable()


def explain_saved_v6(topic_id, expert, score):
    try:
        from src.api.dynamic_topic_v6 import load_active_v6
        from src.ml.train_v6_experts import load_inference, FEATURE_COLUMNS
        data = load_inference()
        frame = data.loc[data['topic_id'].eq(topic_id)]
        if len(frame) != 1:
            raise ValueError('V6 topic row missing or duplicated')
        routed = 'declining' if float(frame.iloc[0]['growth_3y_pct']) < 0 else 'other'
        if expert != routed:
            raise ValueError('V6 expert mismatch')
        bundle = load_active_v6()
        return explain(bundle['models'][expert], frame[FEATURE_COLUMNS], score, expert)
    except Exception:
        LOG.exception('Saved V6 explanation unavailable')
        return unavailable()


def explain_saved_v7(row):
    try:
        from src.ml.keyword_v7_finalize_2026 import read_inference_rows, read_saved_citations, ALL_FEATURES, CITATION_FEATURES
        from src.ingestion.v7_dynamic_keyword import _load_model, MODEL_PATH
        slug = str(row['keyword_id'])
        data = read_inference_rows()
        pub = data.loc[data['keyword_id'].eq(slug)]
        data = read_saved_citations()
        cite = data.loc[data['keyword_id'].eq(slug)]
        if len(pub) != 1 or len(cite) != 1:
            raise ValueError('V7 input row missing or duplicated')
        if float(pub.iloc[0]['publication_count']) != float(cite.iloc[0]['publication_count']):
            raise ValueError('V7 count mismatch')
        # Verify fields retained in the historical prediction CSV as well.
        for source, col, saved in [(pub, 'publication_count', 'publication_count_2025'), (pub, 'growth_1y_pct', 'growth_2025_pct')]+[(cite, c, c) for c in CITATION_FEATURES]:
            if not np.isclose(float(source.iloc[0][col]), float(row[saved]), rtol=0, atol=1e-6):
                raise ValueError('V7 saved feature mismatch: '+col)
        frame = pub.merge(cite[['keyword_id', 'year', *CITATION_FEATURES]], on=['keyword_id','year'], validate='one_to_one')[ALL_FEATURES]
        return explain(_load_model(MODEL_PATH.stat().st_mtime_ns), frame, float(row['model_score']))
    except Exception:
        LOG.exception('Saved V7 explanation unavailable')
        return unavailable()
