from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import Doc, Labels, Vector

FN_COST, FP_COST = 25, 1
BINS = np.array([0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])


def validate(y: Labels, s: Vector, probability: bool = True) -> None:
    if (
        y.ndim != 1
        or s.shape != y.shape
        or len(y) == 0
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(s).all()
    ):
        raise ValueError("Expected aligned binary labels and finite scores")
    if probability and ((s < 0).any() or (s > 1).any()):
        raise ValueError("Probability outside [0,1]")


def metrics(y: Labels, p: Vector, cutoff: float, rank: Vector | None = None) -> Doc:
    validate(y, p)
    s = p if rank is None else rank
    validate(y, s, False)
    alert = p >= cutoff
    tp = int(np.sum(alert & (y == 1)))
    fp = int(alert.sum()) - tp
    fn = int(y.sum()) - tp
    tn = len(y) - tp - fp - fn
    cost = 25 * fn + fp
    both = 0 < int(y.sum()) < len(y)
    return {
        "rows": len(y),
        "positives": int(y.sum()),
        "prevalence": float(y.mean()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "cost": cost,
        "cost_per_10000": cost * 10000 / len(y),
        "positive_rate": float(alert.mean()),
        "average_precision": float(average_precision_score(y, s)) if both else None,
        "roc_auc": float(roc_auc_score(y, s)) if both else None,
        "brier": float(np.mean((p - y) ** 2)),
        "mean_probability": float(p.mean()),
    }


def thresholds(y: Labels, p: Vector, minimum_high_alerts: int = 10) -> Doc:
    validate(y, p)
    if np.unique(y).size != 2:
        raise ValueError("Both classes required to select thresholds")
    order = np.argsort(-p, kind="stable")
    s = p[order]
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    levels = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    n = np.r_[0, ends + 1]
    tp = np.r_[0, np.cumsum(y[order])[ends]]
    cost = FN_COST * (int(y.sum()) - tp) + FP_COST * (n - tp)
    f1 = 2 * tp / (n + int(y.sum()))
    c, f = int(np.argmin(cost)), int(np.argmax(f1))
    high = np.flatnonzero(
        (levels > levels[c]) & (n >= minimum_high_alerts) & (tp / np.maximum(n, 1) >= 0.90)
    )
    return {
        "cost_threshold": float(levels[c]),
        "f1_threshold": float(levels[f]),
        "high_threshold": float(levels[high[-1]]) if len(high) else None,
        "validation_min_cost": int(cost[c]),
        "validation_max_f1": float(f1[f]),
    }


def reliability(y: Labels, p: Vector) -> Doc:
    validate(y, p)
    index = np.searchsorted(BINS[1:-1], p, side="right")
    rows: list[Doc] = []
    ece = 0.0
    for i, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:], strict=True)):
        mask = index == i
        if mask.any():
            predicted, observed = float(p[mask].mean()), float(y[mask].mean())
            rows.append(
                {
                    "lower": float(lo),
                    "upper": float(hi),
                    "n": int(mask.sum()),
                    "predicted": predicted,
                    "observed": observed,
                }
            )
            ece += float(mask.mean()) * abs(predicted - observed)
    return {"bins": rows, "ece": ece}


def decisions(p: Vector, lower: float, upper: float | None) -> list[str]:
    actions = np.where(p >= lower, "manual_review", "approve").astype(object)
    if upper is not None:
        actions[p >= upper] = "high_risk"
    return [str(x) for x in actions]
