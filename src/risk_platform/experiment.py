from __future__ import annotations

import importlib.metadata
import platform
import subprocess
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits
from xgboost import __version__ as xgb_version

from .common import (
    Doc,
    Labels,
    Vector,
    digest,
    fingerprint,
    hashes,
    locked,
    publish_dir,
    read_json,
    utc_now,
    verify,
    write_json,
)
from .data import FEATURES, INPUT, bounds, cut, dataset, labels, partition
from .metrics import FN_COST, FP_COST, decisions, metrics, reliability, thresholds
from .models import NAMES, PREPROCESSING, SEED, RiskModel, fit_model, latency

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plots(path: Path, y: Labels, rank: Vector, p: Vector, m: Doc, title: str) -> None:
    precision, recall, _ = precision_recall_curve(y, rank)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")  # pyright: ignore[reportUnknownMemberType]
    axes[0].plot(recall, precision, color="#145d78")
    axes[0].axhline(float(y.mean()), color="gray", linestyle=":")
    axes[0].set(xlabel="Recall", ylabel="Precision", title=f"AP {m['average_precision']:.3f}")
    bins = reliability(y, p)["bins"]
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].plot(
        [b["predicted"] for b in bins], [b["observed"] for b in bins], "o-", color="#145d78"
    )
    axes[1].set(xlabel="Mean probability", ylabel="Observed fraud fraction", title="Reliability")
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    axes[2].imshow(np.log1p(matrix), cmap="Blues")
    for ij, v in np.ndenumerate(matrix):
        axes[2].text(
            ij[1],
            ij[0],
            str(v),
            ha="center",
            va="center",
            color="white" if ij == (0, 0) else "black",
        )
    axes[2].set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["approve", "alert"],
        yticklabels=["genuine", "fraud"],
        title="Confusion matrix",
    )
    fig.suptitle(title)  # pyright: ignore[reportUnknownMemberType]
    fig.savefig(path, dpi=130)  # pyright: ignore[reportUnknownMemberType]
    plt.close(fig)


def cv_scores(name: str, train: pd.DataFrame) -> list[Doc]:
    a, b = cut(train, 0.5), cut(train, 0.75)
    result: list[Doc] = []
    for end, stop in ((a, b), (b, len(train))):
        history, future = train.iloc[:end], train.iloc[end:stop]
        model, info = fit_model(name, history)
        rank = model.ranking(future[FEATURES])
        m = metrics(labels(future), model.calibrate(rank), 0.5, rank)
        result.append(
            {
                "train": bounds(history),
                "validate": bounds(future),
                "positives": m["positives"],
                "average_precision": m["average_precision"],
                "roc_auc": m["roc_auc"],
                "brier": m["brier"],
                "base": info["base"],
                "calibration": info["calibration"],
            }
        )
    return result


def audit_scores(frame: pd.DataFrame, model: RiskModel, rule: Doc, version: str) -> pd.DataFrame:
    rank = model.ranking(frame[FEATURES])
    p = model.calibrate(rank)
    return pd.DataFrame(
        {
            "transaction_id": frame["transaction_id"].to_numpy(),
            "risk_score": p,
            "ranking_score": rank,
            "decision": decisions(p, rule["cost_threshold"], rule["high_threshold"]),
            "model_version": version,
        }
    )


def load_release(root: Path) -> Doc:
    d = root / "artifacts/release"
    f = read_json(d / "freeze.json")
    verify(d, f["hashes"])
    return f


def load_model(root: Path) -> RiskModel:
    load_release(root)
    obj = joblib.load(root / "artifacts/release/model.joblib")
    if not isinstance(obj, RiskModel):
        raise TypeError("Invalid model bundle")
    return obj


def train(root: Path) -> Doc:
    dest = root / "artifacts/release"
    with locked(root / "artifacts/run.lock"), threadpool_limits(limits=2):
        if dest.exists():
            f = load_release(root)
            if f["dataset_version"] != dataset(root).name:
                raise ValueError("Different dataset already frozen")
            return f
        tr, val = partition(root, "train"), partition(root, "validation")
        manifest = read_json(dataset(root) / "manifest.json")
        x, y = val[FEATURES], labels(val)
        with publish_dir(dest) as stage:
            all_models: dict[str, Doc] = {}
            winner: RiskModel | None = None
            best: tuple[float, int, str] | None = None
            for name in NAMES:
                model, info = fit_model(name, tr)
                rank = model.ranking(x)
                p = model.calibrate(rank)
                rule = thresholds(y, p)
                m = metrics(y, p, rule["cost_threshold"], rank)
                high = rule["high_threshold"]
                all_models[name] = {
                    "fit": info,
                    "validation": m,
                    "policy": rule,
                    "f1_policy_metrics": metrics(y, p, rule["f1_threshold"], rank),
                    "high_tier_metrics": metrics(y, p, high, rank) if high is not None else None,
                    "reliability": reliability(y, p),
                    "raw_brier": None if name == "LinearSVC" else float(np.mean((rank - y) ** 2)),
                    "latency": latency(model, x),
                    "expanding_cv": cv_scores(name, tr),
                }
                plots(stage / f"validation-{name}.png", y, rank, p, m, f"{name} · validation")
                key = (-float(m["average_precision"]), int(m["cost"]), name)
                if best is None or key < best:
                    winner, best = model, key
                print(
                    f"{name}: validation AP={m['average_precision']:.6f}, cost={m['cost']}",
                    flush=True,
                )
            assert winner is not None
            chosen = all_models[winner.name]["policy"]
            joblib.dump(winner, stage / "model.joblib", compress=3)
            version = (
                winner.name
                + "-"
                + fingerprint(
                    {
                        "model": digest(stage / "model.joblib"),
                        "policy": chosen,
                        "dataset": manifest["dataset_version"],
                    }
                )[:12]
            )
            scores = audit_scores(val, winner, chosen, version)
            scores.to_parquet(stage / "validation-scores.parquet", index=False)
            first = scores.drop_duplicates("decision").index.to_list()
            demo = list(dict.fromkeys([*first, *range(min(8, len(val)))]))[:8]
            val[INPUT].iloc[demo].to_parquet(stage / "example-input.parquet", index=False)
            write_json(stage / "comparison.json", all_models)
            source = Path(__file__).parent
            rev = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            f = {
                "selected": winner.name,
                "model_version": version,
                "dataset_version": manifest["dataset_version"],
                "raw_sha256": manifest["raw_sha256"],
                "split": manifest["split"],
                "partition_sha256": manifest["hashes"],
                "features": FEATURES,
                "train_positives": int(labels(tr).sum()),
                "validation_positives": int(y.sum()),
                "policy": chosen,
                "fn_cost": FN_COST,
                "fp_cost": FP_COST,
                "seed": SEED,
                "preprocessing": PREPROCESSING,
                "selection": "highest validation average precision; then cost, then name",
                "protocol_sha256": digest(root / "docs/problem-and-protocol.md"),
                "code_sha256_at_fit": {
                    n: digest(source / n)
                    for n in ("common.py", "data.py", "metrics.py", "models.py", "experiment.py")
                },
                "lock_sha256": digest(root / "uv.lock"),
                "git_revision": rev.stdout.strip() if rev.returncode == 0 else None,
                "versions": {
                    n: importlib.metadata.version(n)
                    for n in ("scikit-learn", "pandas", "numpy", "joblib", "mlflow", "pyarrow")
                }
                | {"python": platform.python_version(), "xgboost": xgb_version},
                "frozen_utc": utc_now(),
                "hashes": hashes(stage),
            }
            write_json(stage / "freeze.json", f)
        return f


def evaluate(root: Path) -> Doc:
    dest = root / "artifacts/evaluation"
    with locked(root / "artifacts/run.lock"), threadpool_limits(limits=2):
        release = load_release(root)
        seal = digest(root / "artifacts/release/freeze.json")
        if dest.exists():
            old = read_json(dest / "report.json")
            if old["freeze_sha256"] != seal:
                raise ValueError("The holdout belongs to a different freeze")
            verify(dest, old["hashes"])
            print("Reused sealed holdout report", flush=True)
            return old
        if dataset(root).name != release["dataset_version"]:
            raise ValueError("Release/dataset mismatch")
        verify(dataset(root), {"test.parquet": release["partition_sha256"]["test.parquet"]})
        model = load_model(root)
        frame = partition(root, "test")
        with publish_dir(dest) as stage:
            scored = audit_scores(frame, model, release["policy"], release["model_version"])
            p = np.asarray(scored["risk_score"], dtype=np.float64)
            rank = np.asarray(scored["ranking_score"], dtype=np.float64)
            y = labels(frame)
            m = metrics(y, p, release["policy"]["cost_threshold"], rank)
            plots(stage / "holdout.png", y, rank, p, m, model.name + " · held-out period")
            scored.to_parquet(stage / "test-scores.parquet", index=False)
            report = {
                "freeze_sha256": seal,
                "model_version": release["model_version"],
                "evaluated_utc": utc_now(),
                "test": m,
                "reliability": reliability(y, p),
                "native_probability_brier": None
                if model.name == "LinearSVC"
                else float(np.mean((rank - y) ** 2)),
                "action_counts": {
                    str(k): int(v) for k, v in scored["decision"].value_counts().items()
                },
                "latency": latency(model, frame[FEATURES]),
                "all_approve_cost": int(y.sum()) * FN_COST,
                "all_alert_cost": len(y) - int(y.sum()),
                "hashes": hashes(stage),
            }
            write_json(stage / "report.json", report)
        return report
