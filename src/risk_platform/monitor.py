from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .batch import read_frame
from .common import Doc, Vector, digest, fingerprint, locked, publish_dir, read_json, write_json
from .data import INPUT, TARGET, dataset, partition, quality, require_columns
from .experiment import load_release
from .metrics import metrics

WATCH = ["Amount", "V1", "V4", "V12", "V14", "V17"]
SCORE_COLUMNS = ["transaction_id", "risk_score", "ranking_score", "decision", "model_version"]


def psi(reference: Vector, later: Vector) -> Doc:
    clean = reference[np.isfinite(reference)]
    if not len(clean) or not len(later):
        raise ValueError("PSI requires two nonempty cohorts")
    edges = np.unique(np.quantile(clean, np.arange(0.1, 1, 0.1)))
    constant = bool(clean.min() == clean.max())

    def counts(x: Vector) -> Vector:
        good = x[np.isfinite(x)]
        if constant:
            bins = [np.sum(good < clean[0]), np.sum(good == clean[0]), np.sum(good > clean[0])]
        else:
            bins = np.bincount(
                np.searchsorted(edges, good, side="right"), minlength=len(edges) + 1
            ).tolist()
        return np.asarray([*bins, len(x) - len(good)], dtype=float)

    r, t = counts(reference), counts(later)
    p, q = (r + 0.5) / (r.sum() + 0.5 * len(r)), (t + 0.5) / (t.sum() + 0.5 * len(t))
    return {
        "psi": float(np.sum((q - p) * np.log(q / p))),
        "edges": edges.tolist(),
        "constant_reference": constant,
        "reference_counts": r.astype(int).tolist(),
        "later_counts": t.astype(int).tolist(),
        "missing_bin": "last; includes nonfinite",
        "smoothing": 0.5,
    }


def validate_ledger(ledger: pd.DataFrame) -> pd.DataFrame:
    require_columns(ledger, ["transaction_id", TARGET, "label_available_second"])
    t = np.asarray(
        pd.to_numeric(ledger["label_available_second"], errors="coerce"), dtype=np.float64
    )
    if (
        ledger.isna().any().any()
        or ledger["transaction_id"].duplicated().any()
        or not ledger[TARGET].isin([0, 1]).all()
        or not np.isfinite(t).all()
        or (t < 0).any()
        or (t != np.floor(t)).any()
    ):
        raise ValueError("Invalid outcome ledger")
    return ledger.assign(label_available_second=t.astype("int64"))


def cohort(
    frame: pd.DataFrame, scores: pd.DataFrame, ledger: pd.DataFrame | None, clock: int, lower: float
) -> tuple[pd.DataFrame, Doc]:
    require_columns(frame, INPUT)
    require_columns(scores, SCORE_COLUMNS)
    joint = frame.merge(
        scores, how="left", on="transaction_id", validate="one_to_one", indicator=True
    )
    if len(frame) != len(scores) or not (joint["_merge"] == "both").all():
        raise ValueError("Scores must match cohort IDs")
    joint = joint.loc[joint["Time"] <= clock].copy()
    if joint.empty:
        raise ValueError("Clock precedes cohort")
    s = np.asarray(joint["risk_score"], dtype=np.float64)
    if not np.isfinite(s).all() or (s < 0).any() or (s > 1).any():
        raise ValueError("Invalid calibrated score")
    q: Doc = {
        "quality": quality(joint[INPUT]),
        "alert_rate": float(np.mean(s >= lower)),
        "score_mean": float(s.mean()),
        "score_p99": float(np.quantile(s, 0.99)),
        "score_p999": float(np.quantile(s, 0.999)),
        "labeled_rows": 0,
        "label_coverage": 0.0,
        "delayed_performance": None,
    }
    if ledger is not None:
        joined = joint.merge(ledger, how="left", on="transaction_id", validate="one_to_one")
        if (joined["label_available_second"] < joined["Time"]).any():
            raise ValueError("Outcome available before transaction")
        mature = joined.loc[joined["label_available_second"] <= clock]
        q["labeled_rows"], q["label_coverage"] = len(mature), len(mature) / len(joint)
        if len(mature):
            q["delayed_performance"] = metrics(
                np.asarray(mature[TARGET], dtype=np.int64),
                np.asarray(mature["risk_score"], dtype=float),
                lower,
                np.asarray(mature["ranking_score"], dtype=float),
            )
    return joint, q


def compare(
    ref: pd.DataFrame,
    later: pd.DataFrame,
    rs: pd.DataFrame,
    ts: pd.DataFrame,
    ledger: pd.DataFrame | None,
    clock: int,
    lower: float,
) -> Doc:
    if ref["Time"].max() >= later["Time"].min():
        raise ValueError("Periods must be nonoverlapping and chronological")
    if len(set(rs["model_version"]) | set(ts["model_version"])) != 1:
        raise ValueError("Scores require the same model version")
    ledger = None if ledger is None else validate_ledger(ledger)
    r, a = cohort(ref, rs, ledger, clock, lower)
    t, b = cohort(later, ts, ledger, clock, lower)
    drift = {
        k: psi(np.asarray(r[k], dtype=float), np.asarray(t[k], dtype=float))
        for k in [*WATCH, "risk_score"]
    }
    triggers = [f"{k} PSI >= 0.20" for k, v in drift.items() if v["psi"] >= 0.20]
    delta = b["alert_rate"] - a["alert_rate"]
    if abs(delta) >= 0.001:
        triggers.append("Alert fraction moved by at least 0.001")
    for name, profile in (("reference", a), ("later", b)):
        q = profile["quality"]
        if sum(q["missing"].values()) or sum(q["invalid_ranges_or_values"].values()):
            triggers.append(f"{name} has missing or invalid values")
    x, y = a["delayed_performance"], b["delayed_performance"]
    if x and y and a["label_coverage"] == b["label_coverage"] == 1:
        if (
            x["average_precision"] is not None
            and y["average_precision"] is not None
            and x["average_precision"] - y["average_precision"] >= 0.05
        ):
            triggers.append("Mature-cohort AP fell by at least 0.05")
        if x["positives"] and y["positives"] and x["recall"] - y["recall"] >= 0.1:
            triggers.append("Mature-cohort recall fell by at least 0.10")
        if x["cost_per_10000"] > 0 and y["cost_per_10000"] >= 1.25 * x["cost_per_10000"]:
            triggers.append("Mature-cohort cost per 10,000 rose by at least 25%")
    return {
        "as_of_second": clock,
        "reference": a,
        "later": b,
        "psi": drift,
        "alert_rate_delta": delta,
        "triggers": triggers,
        "recommendation": "Investigate flagged changes, evaluate a challenger on a new future cohort and obtain approval before retraining."
        if triggers
        else "Continue monitoring and reassess on a longer mature cohort.",
        "performance_alerts_require_full_label_coverage": True,
    }


def monitor_report(
    root: Path, clock: int = 259200, without_labels: bool = False, label_path: Path | None = None
) -> Doc:
    if without_labels and label_path is not None:
        raise ValueError("Specify one label mode")
    release = load_release(root)
    ev = root / "artifacts/evaluation"
    original = read_json(ev / "report.json")
    if (
        release["dataset_version"] != dataset(root).name
        or original["freeze_sha256"] != digest(root / "artifacts/release/freeze.json")
        or digest(ev / "test-scores.parquet") != original["hashes"]["test-scores.parquet"]
    ):
        raise ValueError("Score/dataset integrity mismatch")
    columns = INPUT if without_labels or label_path is not None else [*INPUT, TARGET]
    r, t = partition(root, "validation", columns), partition(root, "test", columns)
    ledger: pd.DataFrame | None = None
    mode = "outcomes unavailable"
    if label_path is not None:
        ledger = read_frame(label_path)
        mode = "supplied outcomes SHA-256 " + digest(label_path)
    elif not without_labels:
        fields = ["transaction_id", "Time", TARGET]
        ledger = pd.concat([r[fields], t[fields]], ignore_index=True)
        ledger["label_available_second"] = ledger.pop("Time") + 86400
        mode = "simulated arrival at event + 86400 seconds"
    m = compare(
        r[INPUT],
        t[INPUT],
        pd.read_parquet(root / "artifacts/release/validation-scores.parquet"),
        pd.read_parquet(ev / "test-scores.parquet"),
        ledger,
        clock,
        release["policy"]["cost_threshold"],
    )
    m.update(
        {
            "label_mode": mode,
            "model_version": release["model_version"],
            "dataset_version": release["dataset_version"],
        }
    )
    d = root / "artifacts/monitoring" / fingerprint(m)[:16]
    with locked(d.parent / "monitor.lock"):
        if not d.exists():
            with publish_dir(d) as stage:
                write_json(stage / "report.json", m)
        elif read_json(d / "report.json") != m:
            raise ValueError("Report integrity mismatch")
    return {"output": str((d / "report.json").relative_to(root)), **m}
