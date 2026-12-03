from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from risk_platform import cli
from risk_platform.api import create_app
from risk_platform.batch import batch
from risk_platform.common import Doc, digest, read_json
from risk_platform.data import FEATURES, partition
from risk_platform.experiment import evaluate, load_model, load_release, train
from risk_platform.models import NAMES
from risk_platform.monitor import monitor_report
from risk_platform.tracking import track


def test_freeze_and_no_holdout_reread(lab: Path) -> None:
    f = load_release(lab)
    c = read_json(lab / "artifacts/release/comparison.json")
    assert set(c) == set(NAMES)
    best = min(
        c, key=lambda n: (-c[n]["validation"]["average_precision"], c[n]["validation"]["cost"], n)
    )
    assert f["selected"] == best and f["policy"] == c[best]["policy"]
    assert c["LinearSVC"]["raw_brier"] is None
    for profile in c.values():
        prev = 0
        for fold in profile["expanding_cv"]:
            assert (
                fold["train"]["last_second"]
                < fold["validate"]["first_second"]
                <= fold["validate"]["last_second"]
                <= f["split"]["train"]["last_second"]
            )
            assert fold["train"]["rows"] > prev
            prev = fold["train"]["rows"]
    with patch(
        "risk_platform.experiment.partition", side_effect=AssertionError("Reopened holdout")
    ):
        assert train(lab) == f
        report = evaluate(lab)
    assert report["freeze_sha256"] == digest(lab / "artifacts/release/freeze.json")
    assert report["evaluated_utc"] >= f["frozen_utc"]


def test_idempotent_batch_and_output_schema(lab: Path) -> None:
    src = lab / "artifacts/release/example-input.parquet"

    def submit(_: int) -> Doc:
        return batch(lab, src)

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(submit, [0, 1])
    assert a == b
    out = pd.read_csv(lab / a["output"])
    assert list(out.columns) == ["transaction_id", "risk_score", "decision", "model_version"]
    assert out["transaction_id"].is_unique and out["model_version"].nunique() == 1
    np.testing.assert_allclose(
        load_model(lab).predict(pd.read_parquet(src)[FEATURES]), out["risk_score"]
    )
    assert set(out["decision"]).issubset({"approve", "manual_review", "high_risk"})
    assert digest(lab / a["output"]) == a["hashes"]["scores.csv"]


def test_rejected_batch_is_atomic(lab: Path, tmp_path: Path) -> None:
    frame = pd.read_parquet(lab / "artifacts/release/example-input.parquet")
    src = tmp_path / "bad.csv"
    frame.assign(chargeback_date=1).to_csv(src, index=False)
    d = lab / "artifacts/batches"
    before = {p for p in d.glob("*") if p.is_dir()}
    with pytest.raises(ValueError, match="unexpected"):
        batch(lab, src)
    assert before == {p for p in d.glob("*") if p.is_dir()}


def test_monitor_report_and_external_ledger(lab: Path, tmp_path: Path) -> None:
    m = monitor_report(lab)
    assert read_json(lab / m["output"])["psi"] == m["psi"] and len(m["psi"]) == 7
    assert m["later"]["delayed_performance"] == evaluate(lab)["test"]
    hidden = monitor_report(lab, without_labels=True)
    assert hidden["later"]["labeled_rows"] == 0 and hidden["psi"] == m["psi"]
    ledger = partition(lab, "test")[["transaction_id", "Class", "Time"]].head(2).copy()
    ledger["label_available_second"] = ledger.pop("Time") + 10
    path = tmp_path / "labels.csv"
    ledger.to_csv(path, index=False)
    other = monitor_report(lab, label_path=path)
    assert other["later"]["labeled_rows"] == 2 and other["reference"]["labeled_rows"] == 0
    with pytest.raises(ValueError, match="label mode"):
        monitor_report(lab, without_labels=True, label_path=path)


def test_mlflow_register_reload_retry(lab: Path) -> None:
    m = track(lab)
    assert len(m["validation_runs"]) == 4 and m["registry_reload_rows"] == 8
    assert m["max_abs_probability_delta"] < 1e-12 and track(lab) == m


def test_http_batch_parity(lab: Path) -> None:
    p = lab / "artifacts/release/example-input.parquet"
    expected = pd.read_csv(lab / batch(lab, p)["output"])
    with TestClient(create_app(lab)) as client:
        assert client.get("/health").json()["model_version"] == expected["model_version"].iloc[0]
        for i, row in enumerate(pd.read_parquet(p).to_dict(orient="records")):
            res = client.post("/score", json=row)
            assert res.status_code == 200
            value = res.json()
            assert value["risk_score"] == pytest.approx(expected["risk_score"].iloc[i], abs=1e-14)
            assert (
                value["transaction_id"] == expected["transaction_id"].iloc[i]
                and value["decision"] == expected["decision"].iloc[i]
            )


def test_http_bad_input(lab: Path) -> None:
    row = pd.read_parquet(lab / "artifacts/release/example-input.parquet").iloc[0].to_dict()
    with TestClient(create_app(lab)) as client:
        for payload in ({**row, "Class": 1}, {**row, "Amount": -1}, {"transaction_id": "id"}):
            assert client.post("/score", json=payload).status_code == 422


@pytest.mark.parametrize(
    "args",
    [
        ["train"],
        ["evaluate"],
        ["batch", "--input", "artifacts/release/example-input.parquet"],
        ["monitor", "--without-labels"],
        ["track"],
    ],
)
def test_real_cli(
    lab: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str]
) -> None:
    monkeypatch.chdir(lab)
    monkeypatch.setattr(sys, "argv", ["risk", *args])
    cli.main()
    s = capsys.readouterr().out
    assert json.loads(s[s.index("{") :])
