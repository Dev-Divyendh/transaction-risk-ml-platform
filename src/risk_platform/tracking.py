from __future__ import annotations

import importlib.metadata
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.pyfunc import load_model as load_registered
from mlflow.sklearn import log_model
from mlflow.tracking import MlflowClient

from .common import Doc, digest, locked, read_json, write_json
from .data import FEATURES
from .experiment import load_model, load_release

EXPERIMENT = "temporal-transaction-risk"
REGISTERED = "TransactionRiskProbability"


def numbers(prefix: str, values: Doc) -> None:
    mlflow.log_metrics(
        {prefix + "." + k: float(v) for k, v in values.items() if isinstance(v, (float, int))}
    )


def existing(client: MlflowClient, experiment: str, key: str) -> str | None:
    runs = client.search_runs(
        [experiment], f"tags.evidence_key = '{key}' and attributes.status = 'FINISHED'"
    )
    return runs[0].info.run_id if runs else None


def common(f: Doc, name: str, params: Doc) -> None:
    mlflow.log_params(
        {
            "model": name,
            "dataset_version": f["dataset_version"],
            "raw_sha256": f["raw_sha256"],
            "preprocessing_version": f["preprocessing"],
            "seed": f["seed"],
            "fn_cost": f["fn_cost"],
            "fp_cost": f["fp_cost"],
            "git_revision": f["git_revision"] or "uncommitted",
            "lock_sha256": f["lock_sha256"],
            **params,
        }
    )
    mlflow.log_dict(f["split"], "split.json")
    mlflow.log_dict(f["code_sha256_at_fit"], "training-source-hashes.json")


def track(root: Path) -> Doc:
    f = load_release(root)
    base = root / "artifacts/release"
    end = root / "artifacts/evaluation"
    report = read_json(end / "report.json")
    seal = digest(base / "freeze.json")
    if report["freeze_sha256"] != seal:
        raise ValueError("Holdout and freeze differ")
    store = root / "artifacts/mlflow"
    with locked(store / "tracking.lock"):
        uri = (store / "mlruns").as_uri()
        registry = "sqlite:///" + str(store / "registry.db")
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(registry)
        client = MlflowClient(tracking_uri=uri, registry_uri=registry)
        experiment = mlflow.set_experiment(EXPERIMENT).experiment_id
        candidates = read_json(base / "comparison.json")
        run_ids: dict[str, str] = {}
        for name, i in candidates.items():
            key = f"{seal}-{name}-validation"
            run_id = existing(client, experiment, key)
            if run_id is None:
                with mlflow.start_run(
                    experiment_id=experiment,
                    run_name=f"{name}-validation",
                    tags={"evidence_key": key, "phase": "validation"},
                ) as run:
                    run_id = run.info.run_id
                    common(f, name, i["fit"]["parameters"])
                    mlflow.log_params({k: v for k, v in i["policy"].items() if "threshold" in k})
                    numbers("validation", i["validation"])
                    numbers("latency", i["latency"])
                    for j, fold in enumerate(i["expanding_cv"], start=1):
                        numbers(f"fold{j}", fold)
                    mlflow.log_dict(i, "validation.json")
                    mlflow.log_artifact(str(base / f"validation-{name}.png"), "plots")
            run_ids[name] = run_id
        key = f"{seal}-holdout"
        final = existing(client, experiment, key)
        example = pd.read_parquet(base / "example-input.parquet")[FEATURES]
        model = load_model(root)
        expected = model.predict(example)
        if final is None:
            with mlflow.start_run(
                experiment_id=experiment,
                run_name="frozen-holdout",
                tags={"evidence_key": key, "phase": "frozen-holdout"},
            ) as run:
                final = run.info.run_id
                common(f, f["selected"], candidates[f["selected"]]["fit"]["parameters"])
                mlflow.log_params({"model_version": f["model_version"], **f["policy"]})
                numbers("test", report["test"])
                numbers("latency", report["latency"])
                for file in [
                    base / "freeze.json",
                    end / "report.json",
                    root / "docs/problem-and-protocol.md",
                ]:
                    mlflow.log_artifact(str(file))
                mlflow.log_artifact(str(end / "holdout.png"), "plots")
                reqs = [
                    f"{n}=={importlib.metadata.version(n)}"
                    for n in (
                        "mlflow",
                        "numpy",
                        "pandas",
                        "scikit-learn",
                        "scipy",
                        "joblib",
                        "cloudpickle",
                    )
                ]
                reqs.extend(
                    [
                        "xgboost-cpu==3.2.0; sys_platform == 'linux' and platform_machine == 'x86_64'",
                        "xgboost==3.2.0; sys_platform != 'linux' or platform_machine != 'x86_64'",
                    ]
                )
                log_model(
                    model,
                    "model",
                    code_paths=[str(Path(__file__).parent)],
                    signature=infer_signature(example, expected),
                    input_example=example.iloc[:2],
                    pip_requirements=reqs,
                )
        matches = [
            v for v in client.search_model_versions(f"name = '{REGISTERED}'") if v.run_id == final
        ]
        registered = (
            matches[0] if matches else mlflow.register_model(f"runs:/{final}/model", REGISTERED)
        )
        model_uri = f"models:/{REGISTERED}/{registered.version}"
        actual = np.asarray(load_registered(model_uri).predict(example), dtype=float).ravel()
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
        summary: Doc = {
            "experiment": EXPERIMENT,
            "experiment_id": experiment,
            "model_version": f["model_version"],
            "registered_model": model_uri,
            "registry_reload_rows": len(actual),
            "max_abs_probability_delta": float(np.max(np.abs(actual - expected))),
            "holdout_run": final,
            "validation_runs": run_ids,
            "holdout_artifacts": [a.path for a in client.list_artifacts(final)],
        }
        write_json(store / "summary.json", summary)
        return summary
