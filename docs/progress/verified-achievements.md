# Temporal Transaction Risk and ML Monitoring Platform

## Portfolio result

A calibrated Random Forest flagged **74 of 56,962 held-out transactions**, including **58 of 75 labeled frauds**. There were **16 genuine alerts and 17 missed positives**. The resulting average precision was **0.7953**, precision **78.38%**, recall **77.33%** and review rate **0.1299%**. All results are retrospective.

The verified repository is available at `/home/agent/Projects/transaction-risk-ml-platform` in the build workspace. The standalone ZIP contains source, pinned data, fitted model, raw command evidence, registry export, tests and documentation. No Git commit was made.

## Scope and source

| Status | Capabilities |
|---|---|
| Implemented and verified | Three content-verified data layers; chronological split; class weighting; four scikit-learn pipelines; calibration; XGBoost early stopping; two expanding folds per candidate; model and threshold freeze; held-out reporting. |
| Implemented and verified | MLflow file tracking and SQLite model registration; idempotent batch scoring; local FastAPI scoring; data quality, PSI, prediction drift, delayed outcomes and human review recommendation. |
| Implemented but not verified on the host service | GitHub Actions workflow. Its commands passed locally. |
| Deferred | Resampling experiments, deployment, production monitoring, Spark and automatic retraining. |

OpenML **creditcard v1, ID 1597**, contains **284,807 rows**, **492 positives** and **0.172749%** positive prevalence. It comes from Worldline and the Machine Learning Group at Université libre de Bruxelles. The observations span two days of European card transactions in September 2013. OpenML labels its licence “Public”; the upstream Kaggle entry specifies Open Database and Database Contents terms. The source recommends the 2015 paper *Calibrating Probability with Undersampling for Unbalanced Classification* by Dal Pozzolo and colleagues.

The original file has **31 columns**. The model uses **29 predictors**, V1–V28 and Amount. Time provides one ordering field, and Class is the target. The identifiers used in the project come from immutable source row position. Raw file size is 73,231,184 bytes. Its SHA-256 is `b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d`. [OpenML](https://www.openml.org/d/1597) · [Original data card](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

| Period | Elapsed seconds, inclusive | Transactions | Positives | Prevalence |
|---|---:|---:|---:|---:|
| Train, including calibration | 0–120,395 | 170,882 | 360 | 0.21067% |
| Validation | 120,396–145,247 | 56,963 | 57 | 0.10006% |
| Test | 145,248–172,792 | 56,962 | 75 | 0.13167% |

All source rows passed schema, types, null, range, target and order checks. Missing values, invalid fields, invalid target labels, decreasing timestamps and duplicate assigned IDs each counted **zero**. There were **1,081 identical source records beyond the first occurrence**. The source has no bank transaction identifier, so the pipeline preserves their multiplicity. All records with the same timestamp stay within one partition. There are zero categorical predictors. Two re-ingestions preserved the manifests, paths and modification times of all nine published files.

## Decision-time and leakage controls

Predict at authorization whether the *current* transaction will eventually receive a fraud label. Observation window is the current event; prediction horizon is zero. Amount and the anonymized PCA values are assumed to be available then. Upstream feature timing and PCA training history cannot be audited. Real investigation dates are absent. A monitoring replay assumes a 24-hour label lag, while retrospective training assumes earlier source labels are already mature.

The earliest 136,705 training rows (263 positives) fit each base estimator. The next 34,177 (97 positives) fit its one-dimensional sigmoid. Imputation and scaling are fitted only on each earlier base window. Median imputation is used for all; scaling is applied to Logistic Regression and LinearSVC. Time, row ID, label and investigation fields are excluded from predictors. Validation and test retain their natural prevalence.

Two expanding folds train on 85,439 and 128,159 initial rows, then validate on the following 42,720 and 42,723. All folds finish inside the outer training period. XGBoost computes negative-to-positive weighting from each actual fit. Its inner stopping run used an earlier 116,199-row prefix followed by 20,506 validation rows, then refit on the full 136,705-row base for 47 rounds. The outer validation and final test remain separate.

## Four-model validation comparison

AP is stepwise average precision. Each model's precision, recall, F1 and cost use its own validation minimum-cost threshold. Latency is the median of 15 warm 512-row calls from the delivered reconstruction.

| Model | AP | ROC-AUC | Precision | Recall | F1 | Alert rate | Cost | Calibrated Brier | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7073 | 0.9392 | 0.5000 | 0.7719 | 0.6069 | 0.1545% | 369 | 0.000415 | 1.323 |
| LinearSVC | 0.3150 | 0.8910 | 0.1973 | 0.5088 | 0.2843 | 0.2581% | 818 | 0.000837 | 1.565 |
| Random Forest | **0.7708** | 0.9410 | 0.7458 | 0.7719 | 0.7586 | 0.1036% | 340 | 0.000345 | 3.906 |
| XGBoost | 0.7609 | **0.9685** | 0.5696 | 0.7895 | 0.6618 | 0.1387% | **334** | 0.000362 | 1.588 |

| Model | Cost cutoff | F1 cutoff | TN / FP / FN / TP | Expanding-fold AP | Native Brier |
|---|---:|---:|---|---|---:|
| Logistic Regression | 0.031981 | 0.354482 | 56,862 / 44 / 13 / 44 | 0.6687 / 0.6821 | 0.033663 |
| LinearSVC | 0.021113 | 0.101843 | 56,788 / 118 / 28 / 29 | 0.6265 / 0.7351 | Raw margin |
| Random Forest | 0.151937 | 0.404917 | 56,891 / 15 / 13 / 44 | 0.7091 / 0.8372 | 0.000546 |
| XGBoost | 0.124527 | 0.808757 | 56,872 / 34 / 12 / 45 | 0.6968 / 0.8459 | 0.014798 |

Random Forest won the prespecified primary ranking metric by about 0.010 AP over XGBoost. XGBoost led on ROC-AUC and had six fewer assumed validation cost units. Only the Random Forest was released to the final test. LinearSVC's raw decision margin supplied its ranking metrics. A separately fitted sigmoid produced the probabilities used for Brier and routing.

The forest used 64 trees, maximum depth 11, minimum leaf size 3 and balanced subsample class weights. Its leading mean-decrease-in-impurity importances were V14 (0.2101), V4 (0.1176) and V12 (0.1139). These describe split usage in this fit. Anonymization and correlated components limit business interpretation. Standardized baseline coefficients are in the comparison artifact.

## Decision policy and final test

| Decision | Calibrated probability | Test count |
|---|---|---:|
| Normal approval | Below 0.15193677142909917 | 56,888 |
| Manual review | At least 0.15193677142909917 and below 0.26080419841384556 | 13 |
| High risk, expedited analyst review | At least 0.26080419841384556 | 61 |

The F1-optimal cutoff **0.4049167572786556** gave validation F1 **0.8283**, 16 false negatives, one false positive and cost 401. At the deployed cost cutoff, the model missed 13 and falsely flagged 15, yielding cost **340**. Expedited review required at least 10 validation alerts and at least 90% observed precision. It qualified with 42 positives among 46 high-risk alerts (91.30%). Both tiers consume review capacity.

| Actual test label | Approved | Flagged for analyst |
|---|---:|---:|
| Genuine | 56,871 | 16 |
| Fraud | 17 | 58 |

Held-out **AP 0.7953, ROC-AUC 0.9502, precision 0.7838, recall 0.7733, F1 0.7785**. The legitimate alert rate was 16/56,887 = 0.0281%. Total review rate was 74/56,962 = **0.1299%**.

The portfolio assumes 25 cost units per miss and 1 per genuine alert. Correct decisions receive zero cost. Total **17 × 25 + 16 × 1 = 441 units**, or **77.42 units per 10,000 transactions**. Approving every transaction would cost 1,875 units under these assumptions. The units omit actual transaction losses, labor on true alerts, customer friction and capacity.

Holdout Brier was **0.0006050** for the native forest and **0.0004400** after sigmoid calibration. Mean predicted risk was **0.1696%** versus **0.1317%** observed. Bin-weighted absolute calibration error was 0.0008914. In the 0.25–0.50 bin, 11 of 15 were positive at a mean predicted risk of 0.415. High-score bins were small. The held-out report includes reliability-bin counts and the PR/calibration/confusion figure.

Original held-out inference on 512 rows took **2.895 ms median / 3.941 ms p95**, measured across 15 warm in-memory calls. Disk, request validation, HTTP and network time are excluded. Timings depend on the host.

## Tracking and inference

The local MLflow file store has five finished runs. It records hyperparameters, preprocessing, dataset and code hashes, split boundaries, seed, costs, thresholds, metrics, reliability, confusion counts, plots and the portable selected model. The registry uses SQLite. The local registry URI is `models:/TransactionRiskProbability/1`. Eight reloaded scores exactly matched the joblib release (maximum absolute difference 0.0).

| Delivered run | MLflow run ID |
|---|---|
| Logistic Regression validation | cab665cee94f4075b3c3385c17208963 |
| LinearSVC validation | 32fce7077d9c4bfc8e685a9033f60710 |
| Random Forest validation | e56de02fc9e24d7db373867b2b3949fb |
| XGBoost validation | 608af33045c543bf98480e92e3b35041 |
| Frozen holdout evidence | 943ff35c08014046aa9760669a14ea15 |

| transaction_id | risk_score | decision | model_version |
|---|---:|---|---|
| om1597-170882 | 0.000000000361612 | approve | RandomForest-8c80e5f3a4d0 |
| om1597-184541 | 0.2156697655 | manual_review | RandomForest-8c80e5f3a4d0 |
| om1597-172787 | 0.9999728005 | high_risk | RandomForest-8c80e5f3a4d0 |

Eight deterministic example records cover all three action tiers. Identical inputs and model reused the same audit and output CSV with SHA-256 `741fe347f764038e1cbb0651e346d337ec83dd0074ce9f3777830ae8c340da2b`. A live loopback HTTP smoke check matched all eight IDs and decisions. The maximum score difference from CSV readback was 1.11 × 10⁻¹⁶. Health returned HTTP 200. A payload containing Class returned HTTP 422.

## Monitoring

| Measure | Validation reference | Later test period |
|---|---:|---:|
| Rows | 56,963 | 56,962 |
| Missing fields / invalid numerical fields | 0 / 0 | 0 / 0 |
| Alert rate | 0.1036% | 0.1299% |
| Mean predicted risk | 0.1541% | 0.1696% |
| Mature-label precision | 0.7458 | 0.7838 |
| Mature-label recall | 0.7719 | 0.7733 |
| Mature-label AP | 0.7708 | 0.7953 |
| Mature-label cost per 10,000 | 59.69 | 77.42 |

| PSI | Amount | V1 | V4 | V12 | V14 | V17 | Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference to later | 0.04118 | 0.01011 | 0.01393 | 0.01153 | 0.00406 | 0.00259 | 0.00052 |

The alert-rate difference was **0.0263 percentage points**. Every monitored PSI stayed below 0.20. Mature-label cost per 10,000 rose **29.71%**, crossing the illustrative 25% investigation trigger. Four additional misses in comparable-sized cohorts accounted for most of that increase while AP and recall rose. Review label coverage, case mix and the missed cases. A fresh challenger evaluation and human approval are required for any retraining decision.

Without labels, the report still computed quality, feature and score drift. At replay second 240,000 all 56,963 reference labels and **19,669 later labels (34.53%)** had matured. At second 259,200 both cohorts were fully labeled under the simulated 86,400-second lag. The report also accepts actual timestamped outcome ledgers.

Data drift concerns inputs. Prediction drift concerns scores or actions. Concept drift concerns the outcome distribution conditional on the inputs. A change in a marginal input distribution alone cannot establish degraded performance or concept drift.

## Engineering evidence and recovery

Ruff lint and format checks passed. Strict Pyright returned zero errors and zero warnings. **41 pytest cases passed**, with **96.28% combined statement/branch coverage**, **97.51% statement coverage** and **91.05% branch coverage**. The pytest transcript retains 11 dependency deprecation warnings. Git whitespace checks passed and the branch has no commits. The recoverable registry compatibility issue was resolved by pinning SQLAlchemy 2.0.45. Hosted CI has yet to run.

The execution workspace reset during the pause. Rebuilding from the retained validation checkpoint recovered **the original content-derived model ID**, dataset hash, all four validation AP values and costs, validation cutoffs and exact batch CSV checksum. The original held-out aggregates and measured latency were restored from terminal output; the original exact holdout execution timestamp was unavailable. The same frozen model rebuilt the feature-only score cache. The mature-label monitoring replay matched every original test metric. A second local MLflow store was created for the delivered repository. This recovery is documented in the progress and evidence files.

## Reproduce

From the repository root, these commands reuse a delivered freeze or execute a new experiment in a clean checkout. The README includes full ZIP extraction commands for both modes, the MLflow UI command, the HTTP example, and the monitoring ledger contract.

```bash
uv sync --locked --python 3.12
uv run --locked risk ingest
uv run --locked risk train
uv run --locked risk evaluate
uv run --locked risk track
uv run --locked risk batch --input artifacts/release/example-input.parquet
uv run --locked risk monitor --without-labels
uv run --locked risk monitor --as-of-seconds 240000
uv run --locked risk monitor --as-of-seconds 259200
uv run --locked python scripts/smoke_api.py
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest -q --cov=risk_platform --cov-report=term-missing
git diff --check
git status --short --branch
```

## Résumé bullets

- Built a Python transaction-risk platform for 284,807 time-ordered transactions, with SHA-256-versioned data layers, chronological validation and four class-weighted classifier pipelines.
- Selected a calibrated Random Forest by validation average precision and tuned analyst routing against a 25:1 miss-to-false-alert cost. On 56,962 held-out transactions, it identified 58 of 75 labeled frauds with 16 false alerts and 0.795 average precision.
- Tracked five runs in local MLflow, verified registry-to-batch probability parity, and implemented delayed-label monitoring that flagged a 29.7% rise in assumed cost per 10,000 transactions.

## 30-second explanation

I built a transaction-risk platform that estimates fraud probability and gives analysts two review priorities. I kept the data in time order, compared four class-weighted models, and selected a calibrated Random Forest by validation average precision. It flagged 74 of the final 56,962 transactions, including 58 of the 75 labeled frauds. My monitoring report also caught a rise in assumed cost even though ranking performance improved.

## Two-minute explanation

I started with the decision an analyst faces at authorization. Given the amount and the anonymized fields available for this event, which transactions deserve review? I pinned the source data, assigned stable identifiers, validated each row and split the two days in chronological order. All transactions in the same second stayed together.

I compared weighted Logistic Regression, Linear SVM, Random Forest and XGBoost. Every candidate fitted its own preprocessing on an early training window. I reserved the next part of training for sigmoid calibration and ran two expanding folds to measure how ranking varied over time. XGBoost also used a separate inner early-stopping window. On the external validation period, Random Forest led on average precision, while XGBoost had slightly lower assumed cost. The model-selection rule had been defined before training.

For the forest, I searched every attainable validation threshold. I assigned 25 illustrative units to a missed positive and one to a genuine alert. I froze the pipeline and two routing thresholds before opening the final period. It flagged 74 transactions, found 58 positives and missed 17. Held-out average precision was 0.795. Batch and HTTP share the policy, and I verified that the local registered model reproduces its probabilities.

Finally, I replayed outcomes arriving one day later. The feature and score distributions showed little movement, but cost per 10,000 rose almost 30%. I would investigate the missed cases and evaluate a challenger on fresh data before proposing any retraining.

## Likely interview questions

**Why average precision?** At 0.173% prevalence, precision at relevant recall levels matters for analyst workload. AP summarizes these trade-offs. XGBoost led ROC-AUC while Random Forest led AP here. The confusion matrix translates that ranking into an actual queue.

**Why is the empirical cutoff 0.152 instead of 0.5 or 1/26?** Under perfectly calibrated probabilities and the assumed costs, approval costs 25p in expectation and alerting costs 1 − p. They cross at 1/26. With imperfect probabilities and only 57 validation positives, the observed minimum over attainable cutoffs was 0.152. I froze that empirical decision and reported its later performance.

**Where could leakage remain?** Training reads the first two partitions only, uses earlier folds and separate calibration, and excludes labels, IDs and time from predictors. The upstream PCA fit window and cardholder identity are unavailable. I cannot audit those two sources of potential leakage or replay real label maturity.

**How did you handle SVM probabilities?** Its decision margin can be negative. I use the margin for ranking and a separately fitted sigmoid for probabilities, Brier score and thresholded decisions.

**Why class weighting instead of SMOTE?** Class weighting made a common first comparison and preserved the observed prevalence in calibration and evaluation. I would test any resampling inside earlier training folds and evaluate the resulting probabilities on later data.

**Why did cost worsen as AP improved?** AP describes all ranking cutoffs. Cost measures the actual frozen operating point and depends on prevalence. Misses rose from 13 to 17 and each miss cost 25 assumed units.

**Would the drift alert justify retraining?** I would check label completeness, changed case mix and the false negatives, then evaluate on a longer future period. PSI can reveal movement without showing a loss in model performance. A retraining proposal needs a measured advantage and approval.

## Limitations and claims to avoid

The data span two days and contain just 57 validation and 75 test positives. There is no cardholder grouping key, measured label lag, known upstream PCA fit, actual fraud-loss model or review-capacity target. Precision in rare high-score bins is uncertain. The 24-hour label lag and 25:1 cost ratio are project assumptions.

Avoid claims of fraud prevented, monetary savings, guaranteed 90% future high-risk precision, real-time throughput, universal model superiority, proven concept drift, production-scale monitoring, cloud deployment, Spark implementation or automatic retraining.
