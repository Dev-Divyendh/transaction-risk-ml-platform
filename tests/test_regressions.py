from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risk_platform.common import read_json, write_json
from risk_platform.data import INPUT
from risk_platform.experiment import evaluate
from risk_platform.models import estimator
from risk_platform.monitor import compare


def test_changed_freeze_cannot_reopen_consumed_holdout(lab: Path, tmp_path: Path) -> None:
    for name in ("release", "evaluation"):
        shutil.copytree(lab / "artifacts" / name, tmp_path / "artifacts" / name)
    manifest = tmp_path / "artifacts/release/freeze.json"
    release = read_json(manifest)
    release["policy"]["cost_threshold"] += 0.01
    write_json(manifest, release)
    with pytest.raises(ValueError, match="different freeze"):
        evaluate(tmp_path)


def test_single_class_prefix_rejected() -> None:
    with pytest.raises(ValueError, match="two classes"):
        estimator("XGBoost", np.zeros(10, dtype=np.int64))


def test_cost_alert_can_fire_with_identical_scores(events: pd.DataFrame) -> None:
    r = events.iloc[:100][INPUT].copy()
    t = r.copy()
    t["Time"] += 1000
    t["transaction_id"] = "later-" + t["transaction_id"]
    probabilities = np.r_[np.ones(10) * 0.9, np.ones(90) * 0.001]

    def scored(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "transaction_id": frame["transaction_id"],
                "risk_score": probabilities,
                "ranking_score": probabilities,
                "decision": np.where(probabilities >= 0.5, "manual_review", "approve"),
                "model_version": "fixture",
            }
        )

    ledger = pd.concat(
        [r[["transaction_id", "Time"]], t[["transaction_id", "Time"]]], ignore_index=True
    )
    ledger["Class"] = 0
    ledger.loc[[0, 1, 15, 100, 101, 115, 116, 117], "Class"] = 1
    ledger["label_available_second"] = ledger.pop("Time") + 10
    report = compare(r, t, scored(r), scored(t), ledger, 9999, 0.5)
    assert report["psi"]["risk_score"]["psi"] == 0
    assert report["alert_rate_delta"] == 0
    assert any("cost per 10,000" in trigger for trigger in report["triggers"])
