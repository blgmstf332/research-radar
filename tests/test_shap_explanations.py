"""Synthetic fixture only; does not train or touch production model files."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.ml.shap_explanations import explain

class TestShapExplanations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = pd.DataFrame(np.random.default_rng(42).normal(size=(200, 11)), columns=[f'f{i}' for i in range(11)])
        cls.model = RandomForestClassifier(n_estimators=30, random_state=42).fit(cls.x, (cls.x.f0+cls.x.f1>.1).astype(int))

    def test_positive_class_and_additivity(self):
        for i in (0,1,10):
            frame=self.x.iloc[[i]]
            score=float(self.model.predict_proba(frame)[0,1])
            result=explain(self.model,frame,score)
            self.assertEqual(result['status'],'ok')
            self.assertEqual(len(result['features']),11)
            self.assertAlmostEqual(result['base_value']+sum(f['contribution'] for f in result['features']),score,places=6)
            self.assertEqual({f['feature']: f['value'] for f in result['features']},frame.iloc[0].to_dict())

    def test_wrong_score(self):
        frame=self.x.iloc[[0]]
        with patch('src.ml.shap_explanations.LOG'):
            self.assertEqual(explain(self.model,frame,1-float(self.model.predict_proba(frame)[0,1]))['status'],'unavailable')

    def test_wrong_feature_order(self):
        frame=self.x.iloc[[0],::-1]
        with patch('src.ml.shap_explanations.LOG'):
            self.assertEqual(explain(self.model,frame,0.5)['status'],'unavailable')

    def test_failed_shap_import(self):
        frame=self.x.iloc[[0]]
        score=float(self.model.predict_proba(frame)[0,1])
        with patch('src.ml.shap_explanations._explainer',side_effect=ImportError('test')), patch('src.ml.shap_explanations.LOG'):
            result=explain(self.model,frame,score)
        self.assertEqual(result['status'],'ok')
        self.assertIn('Python fallback',result['method'])
        self.assertEqual(len(result['features']),11)
        self.assertAlmostEqual(result['base_value']+sum(f['contribution'] for f in result['features']),score,places=6)

    def test_both_methods_fail(self):
        frame=self.x.iloc[[0]]
        score=float(self.model.predict_proba(frame)[0,1])
        with patch('src.ml.shap_explanations._explainer',side_effect=ImportError('test')), patch('src.ml.shap_explanations._python_tree_shap',side_effect=ValueError('test')), patch('src.ml.shap_explanations.LOG'):
            self.assertEqual(explain(self.model,frame,score)['status'],'unavailable')

    def test_exact_fallback_against_known_tree(self):
        # One binary split: base 0.5, known class 1 => contribution 0.5.
        x=pd.DataFrame({'signal':[0.,0.,1.,1.],'unused':[0.,0.,0.,0.]})
        m=RandomForestClassifier(n_estimators=1,bootstrap=False,max_features=None,random_state=42).fit(x,[0,0,1,1])
        with patch('src.ml.shap_explanations._explainer',side_effect=ImportError('test')), patch('src.ml.shap_explanations.LOG'):
            result=explain(m,x.iloc[[2]],1.)
        self.assertEqual(result['status'],'ok')
        self.assertAlmostEqual(result['base_value'],.5)
        contrib={r['feature']:r['contribution'] for r in result['features']}
        self.assertAlmostEqual(contrib['signal'],.5)
        self.assertAlmostEqual(contrib['unused'],0.)
