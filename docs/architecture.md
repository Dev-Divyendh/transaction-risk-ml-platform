# Architecture

```mermaid
flowchart TD
    raw["Raw snapshot and checksum"] --> valid["Validate and assign IDs"]
    valid --> split["Group and split by time"]
    split --> tr["Earliest 60 percent"]
    split --> val["Middle 20 percent"]
    split --> test["Latest 20 percent"]
    tr --> fits["Fit and calibrate four candidates"]
    fits --> select["Select by AP and choose cutoffs"]
    val --> select
    select --> release["Freeze model and decisions"]
    release --> score["Batch and HTTP"]
    release --> eval["Evaluate and seal scores"]
    test --> eval
    eval --> mon["Monitor drift and delayed outcomes"]
    val --> mon
```

| File under src/risk_platform | Responsibility |
|---|---|
| common.py | SHA-256, deterministic serialization, POSIX locks, staging directories and atomic publication. |
| data.py | Pinned OpenML source, numerical and label contract, stable row IDs, chronological partitions and validation manifests. |
| models.py | Training-only imputation/scaling, class weights, XGBoost inner early stopping, chronological sigmoid calibration, measured CPU latency. |
| metrics.py | Rank metrics, probability metrics, binned calibration, tied-score threshold sweep and three-way decisions. |
| experiment.py | Two expanding folds for each candidate, validation selection, freeze, single-use test report, PR/reliability/confusion plots. |
| batch.py and api.py | Shared scoring implementation. Batch key includes input bytes, model version and scoring contract. The endpoint loads the verified release once per worker. |
| tracking.py | Idempotent MLflow logging by freeze hash and phase, local registry and prediction parity. |
| monitor.py | One-to-one prediction joins, feature/score PSI, score and alert-rate shifts, label availability and approval-gated recommendations. |

## Physical layers

`data/raw/<sha256>/` stores the original read-only 73,231,184-byte snapshot and provenance. `data/validated/<version>/` includes normalized rows, a quality report and checksums. `data/curated/<version>/` contains three separate chronological Parquet files, the predictor allowlist, ordering boundaries and hashes. The version travels through model, inference and monitoring manifests. Published outputs are atomic under a local lock. Retries verify and reuse the materialized version.

## Statistical boundaries

The original dataset has one relative time field, 29 predictors and a binary target. The project adds ID from immutable source row position. All timestamp ties stay together; features exclude time and ID. The base estimators use the earliest 136,705 rows. The following 34,177 rows fit one sigmoid per candidate without class weighting. For the two expanding folds, both base and calibration windows start afresh within their historical prefix. For XGBoost, early stopping has a later inner validation slice and an earlier transformation fit. Each final base classifier is refit with the selected tree count on its complete base window. The recovered classifier uses 47 boosting rounds for XGBoost and 64 trees for Random Forest.

The freeze ties weights, thresholds, source, partitions, implementation and lockfile to a release. The model version derives from the model bytes, policy and dataset. Held-out scores and validation scores are cached for monitoring. Hashes detect accidental file changes. They are local integrity checks.

## Drift and response

Data drift changes incoming feature distributions. Prediction drift changes risk scores or alert rates. Concept drift changes the relationship between predictors and the label. A marginal feature drift signal can occur while the classifier performs equally well, and stable marginals can hide changes in interactions or outcomes.

PSI uses the reference's quantile boundaries for both windows. A separate nonfinite bin and a 0.5 pseudocount keep empty-bin calculations finite. Constant reference values have below/equal/above bins. Mature outcomes are joined by ID and replay time. The project reports the denominator with every delayed-label metric. Feature and prediction checks continue before labels arrive. No retraining routine is triggered.
