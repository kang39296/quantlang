"""Regression checks for grouped forecast evaluation and portability."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

module_path = Path(__file__).resolve().parents[1] / "scripts/parallel_forecast.py"
spec = importlib.util.spec_from_file_location("parallel_forecast", module_path)
forecast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(forecast)


def test_calibration_folds_cannot_contain_translated_test_questions():
    first = pd.DataFrame({"sample_id": ["i"], "language": ["en"]})
    translated = first.assign(language="ko")
    with pytest.raises(ValueError, match="Question IDs shared"):
        forecast.disjoint(first, translated)


def test_single_class_calibrator_uses_only_calibration_responses():
    data = pd.DataFrame({"CW": [1, 1], "raw": [0.1, 0.9]})
    test = pd.DataFrame({"raw": [0.01, 0.99]})
    np.testing.assert_allclose(forecast.platt(data,test), [2.5/3]*2)


def test_reliability_includes_unit_probability_and_cluster_resampling():
    y = np.array([0,1,0,1])
    p = np.array([0.,1.,.1,.9])
    ids = np.array([0,0,1,1])
    weights = np.array([[1,1],[2,0],[0,2]])
    ece, rows = forecast.ece_and_bins(y,p,ids,weights)
    np.testing.assert_allclose(ece,[.05,0,.1])
    assert sum(r["n"] for r in rows)==4


def test_holdout_excludes_language_and_question_from_every_fit(monkeypatch):
    df = pd.DataFrame([dict(sample_id=f"q{i}", language=language,fold=i%5, CW=i%2,top_gap=float(i+1))
                       for i in range(10) for language in ["en","es","ko"]])
    class Model:
        def __init__(self,train):
            self.train=train
        def predict_proba(self,test):
            assert not set(test.language)&set(self.train.language)
            forecast.disjoint(self.train,test)
            return np.tile([.5,.5],(len(test),1))
    monkeypatch.setattr(forecast,"fit_model",lambda train,name,aware: Model(train))
    result=forecast.ablate(df,df,True)
    assert len(result)==len(df)
    assert not result.duplicated(["sample_id","language"]).any()


def test_unidentifiable_calibration_slope_is_flagged():
    beta, influence = forecast.calibration_diagnostic(np.array([0,1,1]),np.array([.1,.7,.9]),np.arange(3))
    assert np.isnan(beta).all() and np.isnan(influence).all()
