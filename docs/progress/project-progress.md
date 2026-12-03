# Project progress

| Status | Work | Evidence |
|---|---|---|
| Implemented and verified | Independent repository, Python 3.12, uv lock, Ruff, strict Pyright, Pytest and coverage | `artifacts/evidence/quality-gate.txt`, `pytest.txt`, `coverage.json` |
| Implemented and verified | Pinned OpenML snapshot, raw/validated/curated layers, data contract, time-grouped split, idempotent ingestion | `data/`, `artifacts/evidence/data-quality.json`, `ingestion-replay.json` |
| Implemented and verified | Four weighted pipelines, expanding-window folds, independent calibration, XGBoost early stopping, AP ranking and both thresholds | `artifacts/release/comparison.json`, `training.txt`, original validation checkpoint |
| Implemented and verified | Frozen Random Forest, held-out metrics, calibration, operational decisions and latency | `artifacts/release/freeze.json`, `artifacts/evaluation/report.json`, `holdout.png` |
| Implemented and verified | Local MLflow tracking, SQLite registry, repeat-safe logging and exact prediction parity | `artifacts/evidence/mlflow-runs.json`, `mlflow-summary.json` |
| Implemented and verified | CSV and Parquet batch inference, checked output hashes, local FastAPI and HTTP parity | `artifacts/batches/`, `artifacts/evidence/api-smoke.json` |
| Implemented and verified | No-label, partial-label and mature monitoring windows; cost review trigger | `artifacts/evidence/monitoring*.json` |
| Implemented but not verified | Hosted GitHub Actions execution | Workflow exists; equivalent commands passed locally. |
| Planned | Independent evaluation on a longer future cohort with recorded adjudication delays | Requires a new data source. |
| Deferred | Resampling experiments, production deployment, Spark and automatic retraining | Outside this local class-weighted experiment. |

## Evidence history

1. The original OpenML download and data contract preceded the model fits. The hash-checked Parquet contained Time and Class, so the synthetic fallback was unnecessary.
2. Two validation-only runs returned the same model choice and exact policy cutoffs. The final forest uses a single worker for deterministic aggregation. The initial frozen release was evaluated once. The original held-out run was `a343780a01ca40c7a97b11dedc72fb77` in the initial local MLflow store.
3. A SQLAlchemy 2.1 incompatibility initially prevented local registration. Pinning SQLAlchemy 2.0.45 restored it. The endpoint was added after the core workflow had passed its checks.
4. The environment reset during the pause. The saved validation checkpoint survived. Reconstruction used the original source bytes, predeclared parameters and validation-only training. The model's content-derived ID remained `RandomForest-8c80e5f3a4d0`. All four validation AP values and costs, every deployed threshold, and the output CSV checksum matched the original.
5. The original aggregate holdout report and latency were restored from terminal output. Its exact wall-clock time was lost. The recovery scored the already-established final cohort using feature-only input to rebuild the ID-keyed cache. The calibration figure was regenerated. The mature-label monitoring join independently matched every recorded test metric. There was no new selection event. The portable MLflow export contains new run IDs for the same model.
6. Final regression checks include freeze mismatch rejection, single-class training rejection and a cost alert with identical score distributions. No Git commits or pushes were made.
