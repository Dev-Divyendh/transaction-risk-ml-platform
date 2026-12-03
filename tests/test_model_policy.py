from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from risk_platform.data import FEATURES, cut, windows
from risk_platform.metrics import decisions, metrics, reliability, thresholds
from risk_platform.models import NAMES, fit_model


def test_confusion_cost_ap_brier() -> None:
    y = np.array([1, 0, 1, 0], dtype=np.int64)
    p = np.array([0.9, 0.8, 0.6, 0.1])
    m = metrics(y, p, 0.7)
    assert [m[k] for k in ("tn", "fp", "fn", "tp")] == [1, 1, 1, 1] and m["cost"] == 26
    assert m["f1"] == m["precision"] == m["recall"] == m["positive_rate"] == 0.5
    assert m["average_precision"] == pytest.approx((1 + 2 / 3) / 2) and m["roc_auc"] == 0.75
    assert m["brier"] == pytest.approx((0.01 + 0.64 + 0.16 + 0.01) / 4)
    assert sum(x["n"] for x in reliability(y, p)["bins"]) == 4
    assert metrics(y * 0, p, 0.7)["roc_auc"] is None


def test_thresholds_exhaustive_and_tie_aware() -> None:
    rng = np.random.default_rng(88)
    for _ in range(15):
        y = rng.integers(0, 2, 25, dtype=np.int64)
        p = np.round(rng.random(25), 1)
        cutoffs = [float(np.nextafter(p.max(), np.inf)), *sorted(set(p.tolist()), reverse=True)]
        scores = [metrics(y, p, t) for t in cutoffs]
        rule = thresholds(y, p)
        assert (
            rule["cost_threshold"]
            == cutoffs[min(range(len(scores)), key=lambda i: scores[i]["cost"])]
        )
        assert (
            rule["f1_threshold"] == cutoffs[max(range(len(scores)), key=lambda i: scores[i]["f1"])]
        )
    rule = thresholds(np.array([1, *([0] * 25)]), np.full(26, 0.1))
    assert rule["cost_threshold"] > 0.1 and rule["high_threshold"] is None


def test_actions_and_score_validation() -> None:
    assert decisions(np.array([0.1, 0.2, 0.69, 0.7, 0.9]), 0.2, 0.7) == [
        "approve",
        "manual_review",
        "manual_review",
        "high_risk",
        "high_risk",
    ]
    assert decisions(np.array([0.7]), 0.2, None) == ["manual_review"]
    with pytest.raises(ValueError, match="Probability"):
        metrics(np.array([1]), np.array([2.0]), 0.5)
    with pytest.raises(ValueError, match="Both classes"):
        thresholds(np.array([0]), np.array([0.1]))


def test_transforms_fit_only_on_early_training(events: pd.DataFrame) -> None:
    parts = windows(events)
    tr = parts["train"].copy()
    k = cut(tr, 0.8)
    tr.loc[tr.index[k:], "Amount"] += 100000
    model, info = fit_model("LogisticRegression", tr)
    prep = model.pipeline.named_steps["features"]
    assert isinstance(prep, ColumnTransformer)
    steps = prep.named_transformers_["numeric"].named_steps
    imputer, scale = steps["impute"], steps["scale"]
    assert isinstance(imputer, SimpleImputer) and isinstance(scale, StandardScaler)
    np.testing.assert_allclose(imputer.statistics_, tr[FEATURES].iloc[:k].median())
    np.testing.assert_allclose(scale.mean_, tr[FEATURES].iloc[:k].mean())
    before = scale.mean_.copy()
    for part in ("validation", "test"):
        model.predict(parts[part][FEATURES].assign(Amount=1e9))
    np.testing.assert_array_equal(before, scale.mean_)
    assert info["base"]["last_second"] < info["calibration"]["first_second"]


@pytest.mark.parametrize("name", NAMES)
def test_fixed_seed_repeatability(events: pd.DataFrame, name: str) -> None:
    parts = windows(events)
    a, i = fit_model(name, parts["train"])
    b, _ = fit_model(name, parts["train"])
    x = parts["validation"][FEATURES]
    np.testing.assert_allclose(a.predict(x), b.predict(x), rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.ranking(x), b.ranking(x), rtol=0, atol=1e-12)
    assert ((a.predict(x) >= 0) & (a.predict(x) <= 1)).all()
    if name == "LinearSVC":
        assert (a.ranking(x) < 0).any()
    if name == "XGBoost":
        early = i["early_stopping"]
        assert early["fit"]["last_second"] < early["validation"]["first_second"]
        n, p = i["base"]["rows"], i["base_positives"]
        assert i["parameters"]["scale_pos_weight"] == (n - p) / p
