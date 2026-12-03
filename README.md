# Temporal Transaction Risk and ML Monitoring Platform

A local Python 3.12 service estimates the probability that an individual transaction will receive a fraud label. It routes transactions to normal approval, manual review or expedited review. The locally verified Random Forest found 58 of 75 labeled frauds among 56,962 held-out transactions and sent 16 genuine transactions to analysts.

[Verified results and interview guide](docs/progress/verified-achievements.md) · [Problem and pre-fit protocol](docs/problem-and-protocol.md) · [Architecture](docs/architecture.md) · [Progress evidence](docs/progress/project-progress.md)

## Clone and run

Use Python 3.12 and uv on macOS or Linux. The repository includes benchmark evidence, tests and reproducible source. Training generates the model locally. The original OpenML data are fetched and SHA-256-verified by the ingestion command.

```bash
git clone https://github.com/Dev-Divyendh/transaction-risk-ml-platform.git
cd transaction-risk-ml-platform
uv sync --locked --python 3.12
uv run --locked risk ingest
uv run --locked risk train
uv run --locked risk evaluate
uv run --locked risk track
uv run --locked risk batch --input artifacts/release/example-input.parquet
uv run --locked risk monitor
uv run --locked python scripts/smoke_api.py
```

A fresh clone trains and evaluates the four candidates. Repeated commands reuse the locally frozen release and held-out report. The original benchmark covers two days and 75 held-out positives. Its cost ratio and label-delay replay are portfolio assumptions.

## Restore and use the delivered run

The verified repository is accessible at `/home/agent/Projects/transaction-risk-ml-platform` in the build workspace. The ZIP includes the original Parquet, all three data layers, fitted model, scores, plots, original-run evidence and reconstructed MLflow export. It excludes the virtual environment and Git internals. Use Python 3.12 and uv on macOS or Linux. Verification ran on Linux x86-64.

```bash
mkdir -p ~/Projects
unzip -n ~/Downloads/transaction-risk-ml-platform.zip -d ~/Projects
cd ~/Projects/transaction-risk-ml-platform
git init -b main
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
```

In a populated checkout, ingest verifies the existing artifacts and train/evaluate reuse the frozen results. Tracking writes a new working store under the current machine's path. The archive preserves the delivered machine's MLflow store under `artifacts/recorded-mlflow/`, including its run records and SQLite registry.

## Refit in a separate directory

These commands preserve the delivered experiment and reconstruct the derived data, models, validation results, thresholds and test evaluation from the pinned raw input. A source-only checkout downloads the identical object when no raw snapshot exists. An explicit `risk ingest --source /path/to/original.parquet` accepts the pinned bytes.

```bash
replay_dir=$(mktemp -d)
unzip -q ~/Downloads/transaction-risk-ml-platform.zip -d "$replay_dir" -x 'transaction-risk-ml-platform/artifacts/*' 'transaction-risk-ml-platform/data/validated/*' 'transaction-risk-ml-platform/data/curated/*' 'transaction-risk-ml-platform/data/CURRENT.json'
cd "$replay_dir/transaction-risk-ml-platform"
git init -b main
uv sync --locked --python 3.12
uv run --locked risk ingest
uv run --locked risk train
uv run --locked risk evaluate
uv run --locked risk track
uv run --locked risk batch --input artifacts/release/example-input.parquet
uv run --locked risk monitor
uv run --locked python scripts/smoke_api.py
```

## Quality gate

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pyright
uv run --locked pytest -q --cov=risk_platform --cov-report=term-missing
git diff --check
git status --short --branch
```

Strict Pyright checks source, tests and the HTTP smoke script. Small third-party stubs describe the library interfaces used by this code. Pytest uses deterministic fixtures and actual estimators, file operations, HTTP handlers and the local registry. Reported experiment metrics come from OpenML. The GitHub Actions definition has been written. The checks above ran locally.

## Inputs, outputs and commands

| Command | Input and result |
|---|---|
| `risk ingest` | SHA-256-verifies OpenML, validates the source schema and writes versioned raw, validated and curated data. |
| `risk train` | Reads train and validation only, fits four temporal pipelines and their expanding folds, then atomically publishes `artifacts/release/`. |
| `risk evaluate` | Checks the freeze, evaluates a fresh release once and seals `artifacts/evaluation/`. A repeated invocation returns the previous report. |
| `risk batch --input <file>` | Accepts CSV or Parquet. Writes `artifacts/batches/<id>/scores.csv` and its input/model/output audit. |
| `risk monitor` | Compares validation with the later cohort, joins cached scores and eligible labels, and writes a content-addressed JSON report. |
| `risk track` | Logs four validation runs and the held-out run, registers a portable probability model locally, and checks reloaded probabilities against joblib. |
| `risk serve --port 8765` | Serves the same frozen policy on loopback through GET /health and POST /score. |

Batch input has unique nonblank `transaction_id`, integer-valued nonnegative `Time`, finite components V1–V28 and nonnegative `Amount`. It rejects missing fields and unexpected columns. IDs and Time support alignment and ordering. Model features are V1–V28 and Amount. Output columns are transaction_id, risk_score, decision and model_version.

For a pre-label replay use `--without-labels`. For an external ledger use `risk monitor --labels outcomes.csv --as-of-seconds 259200`. Ledger columns are transaction_id, Class and label_available_second. The default simulated delay is 86,400 seconds. Missing or future ledger entries stay unlabeled, and performance triggers require full label maturity.

To inspect the local registry and runs:

```bash
uv run --locked mlflow server --backend-store-uri "file://$PWD/artifacts/mlflow/mlruns" --registry-store-uri "sqlite:///$PWD/artifacts/mlflow/registry.db" --host 127.0.0.1 --port 5000
```

To score the included example over HTTP:

```bash
uv run --locked risk serve --port 8765
```

In another terminal in this directory:

```bash
curl -sS http://127.0.0.1:8765/health
uv run --locked python -c 'import pandas as pd; print(pd.read_parquet("artifacts/release/example-input.parquet").iloc[1].to_json(double_precision=15))' | curl -sS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:8765/score
```

## Data attribution

OpenML creditcard v1, ID 1597, mirrors data collected in a collaboration between Worldline and the Machine Learning Group of Université libre de Bruxelles. The credited contributors are Andrea Dal Pozzolo, Olivier Caelen and Gianluca Bontempi. The OpenML licence field is “Public”. The upstream Kaggle licence entry identifies “Database: Open Database, Contents: Database Contents”. This archive includes the original snapshot, the publisher metadata and locally derived representations. The source requests citation of Dal Pozzolo, Caelen, Johnson and Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM, 2015.

[OpenML data card](https://www.openml.org/d/1597) · [OpenML metadata](docs/openml-1597.json) · [Original provider](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) · [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/mlg-ulb/creditcardfraud) · [ODbL](https://opendatacommons.org/licenses/odbl/1-0/) · [DbCL](https://opendatacommons.org/licenses/dbcl/1-0/)
