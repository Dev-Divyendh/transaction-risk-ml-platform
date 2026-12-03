from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from .common import Doc, Labels, Vector
from .data import FEATURES, bounds, cut, labels, require_columns

NAMES = ("LogisticRegression", "LinearSVC", "RandomForest", "XGBoost")
SEED = 741
PREPROCESSING = "allowlist29-median-optional-standardize-v1"


def preprocessor(scaled: bool) -> ColumnTransformer:
    steps: list[tuple[str, SimpleImputer | StandardScaler]] = [
        ("impute", SimpleImputer(strategy="median"))
    ]
    if scaled:
        steps.append(("scale", StandardScaler()))
    return ColumnTransformer([("numeric", Pipeline(steps), FEATURES)], remainder="drop")


def estimator(
    name: str, y: Labels, rounds: int = 160, early: bool = False
) -> LogisticRegression | LinearSVC | RandomForestClassifier | XGBClassifier:
    pos = int(y.sum())
    if not 0 < pos < len(y):
        raise ValueError("Model fitting requires two classes")
    if name == "LogisticRegression":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=SEED)
    if name == "LinearSVC":
        return LinearSVC(
            C=0.1, class_weight="balanced", dual=False, max_iter=3000, random_state=SEED
        )
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=64,
            max_depth=11,
            min_samples_leaf=3,
            max_samples=0.65,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=SEED,
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=rounds,
            max_depth=4,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_weight=5,
            reg_lambda=5,
            tree_method="hist",
            n_jobs=2,
            eval_metric="aucpr",
            random_state=SEED,
            scale_pos_weight=(len(y) - pos) / pos,
            early_stopping_rounds=15 if early else None,
        )
    raise ValueError(f"Unknown model {name}")


def calibration_input(name: str, rank: Vector) -> Vector:
    if name == "LinearSVC":
        return rank.reshape(-1, 1)
    p = np.clip(rank, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


@dataclass
class RiskModel:
    name: str
    pipeline: Pipeline
    sigmoid: LogisticRegression

    def ranking(self, features: pd.DataFrame) -> Vector:
        require_columns(features, FEATURES)
        if self.name == "LinearSVC":
            return np.asarray(self.pipeline.decision_function(features), dtype=float)
        return np.asarray(self.pipeline.predict_proba(features), dtype=float)[:, 1]

    def calibrate(self, rank: Vector) -> Vector:
        return np.asarray(
            self.sigmoid.predict_proba(calibration_input(self.name, rank)), dtype=float
        )[:, 1]

    def predict(self, features: pd.DataFrame) -> Vector:
        return self.calibrate(self.ranking(features))


def fit_model(name: str, train: pd.DataFrame) -> tuple[RiskModel, Doc]:
    k = cut(train, 0.8)
    base, cal = train.iloc[:k], train.iloc[k:]
    x, y = base[FEATURES], labels(base)
    info: Doc = {
        "base": bounds(base),
        "calibration": bounds(cal),
        "base_positives": int(y.sum()),
        "calibration_positives": int(labels(cal).sum()),
        "preprocessing": PREPROCESSING,
    }
    rounds = 160
    if name == "XGBoost":
        j = cut(base, 0.85)
        probe = estimator(name, y[:j], early=True)
        assert isinstance(probe, XGBClassifier)
        pr = preprocessor(False)
        tx = pr.fit_transform(x.iloc[:j])
        vx = pr.transform(x.iloc[j:])
        probe.fit(tx, y[:j], eval_set=[(vx, y[j:])], verbose=False)
        rounds = int(probe.best_iteration) + 1
        info["early_stopping"] = {
            "fit": bounds(base.iloc[:j]),
            "validation": bounds(base.iloc[j:]),
            "rounds_cap": 160,
            "rounds_used": rounds,
            "patience": 15,
            "metric": "aucpr",
            "inner_scale_pos_weight": (j - int(y[:j].sum())) / int(y[:j].sum()),
        }
    cls = estimator(name, y, rounds=rounds)
    pipeline = Pipeline([("features", preprocessor(name in NAMES[:2])), ("classifier", cls)])
    pipeline.fit(x, y)
    sigmoid = LogisticRegression(C=1000, max_iter=1000, random_state=SEED)
    model = RiskModel(name, pipeline, sigmoid)
    sigmoid.fit(calibration_input(name, model.ranking(cal[FEATURES])), labels(cal))
    if float(sigmoid.coef_[0, 0]) <= 0:
        raise ValueError("Calibration slope must be positive")
    info["sigmoid"] = {
        "C": 1000,
        "slope": float(sigmoid.coef_[0, 0]),
        "intercept": float(sigmoid.intercept_[0]),
    }
    info["parameters"] = {
        k: ("NaN" if isinstance(v, float) and np.isnan(v) else v)
        for k, v in cls.get_params(deep=False).items()
    }
    if isinstance(cls, RandomForestClassifier):
        info["importance_mdi"] = dict(
            zip(FEATURES, np.asarray(cls.feature_importances_, dtype=float).tolist(), strict=True)
        )
    if isinstance(cls, LogisticRegression):
        info["standardized_coefficients"] = dict(
            zip(FEATURES, np.asarray(cls.coef_)[0].tolist(), strict=True)
        )
    return model, info


def latency(model: RiskModel, x: pd.DataFrame) -> Doc:
    rows = x.iloc[:512]
    model.predict(rows)
    timings: list[float] = []
    for _ in range(15):
        start = perf_counter_ns()
        model.predict(rows)
        timings.append((perf_counter_ns() - start) / 1e6)
    return {
        "batch_rows": len(rows),
        "repetitions": 15,
        "median_ms": float(np.median(timings)),
        "p95_ms": float(np.percentile(timings, 95)),
    }
