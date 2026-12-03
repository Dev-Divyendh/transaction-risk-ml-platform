from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from risk_platform.data import INPUT
from risk_platform.monitor import compare, psi, validate_ledger


def scores(frame: pd.DataFrame) -> pd.DataFrame:
    p = np.linspace(0.001, 0.9, len(frame))
    return pd.DataFrame(
        {
            "transaction_id": frame["transaction_id"],
            "risk_score": p,
            "ranking_score": p,
            "decision": np.where(p >= 0.5, "manual_review", "approve"),
            "model_version": "v1",
        }
    )


def test_psi_edges_and_constant_reference() -> None:
    r = np.arange(100, dtype=float)
    assert psi(r, r)["psi"] == 0
    shifted = psi(r, np.r_[np.full(99, 300.0), np.nan])
    assert shifted["psi"] > 0.2 and shifted["later_counts"][-1] == 1
    assert sum(shifted["reference_counts"]) == 100
    assert psi(np.ones(50), np.full(50, 2.0))["psi"] > 0.2
    with pytest.raises(ValueError):
        psi(np.array([np.nan]), np.array([1.0]))


def test_late_outcomes_and_quality(events: pd.DataFrame) -> None:
    ref, cur = events.iloc[:30].copy(), events.iloc[30:60].copy()
    cur.loc[cur.index[0], "Amount"] = -2.0
    cur.loc[cur.index[1], "V4"] = np.nan
    ledger = events.iloc[:60][["transaction_id", "Time", "Class"]].copy()
    ledger["label_available_second"] = ledger.pop("Time") + 15
    r, t = scores(ref), scores(cur)
    m = compare(ref[INPUT], cur[INPUT], r, t, ledger, 25, 0.5)
    assert m["reference"]["labeled_rows"] == 30 and m["later"]["labeled_rows"] == 3
    assert m["later"]["quality"]["invalid_ranges_or_values"]["Amount"] == 1
    assert m["later"]["quality"]["missing"]["V4"] == 1
    assert m["later"]["quality"]["unseen_categories"] == {}
    assert m["later"]["delayed_performance"]["rows"] == 3
    mature = compare(ref[INPUT], cur[INPUT], r, t, ledger, 50, 0.5)
    assert mature["later"]["labeled_rows"] == 30
    hidden = compare(ref[INPUT], cur[INPUT], r, t, None, 50, 0.5)
    assert hidden["later"]["delayed_performance"] is None
    assert hidden["psi"] == m["psi"]


def test_alignment_and_outcome_integrity(events: pd.DataFrame) -> None:
    r, t = events.iloc[:30][INPUT], events.iloc[30:60][INPUT]
    rs, ts = scores(r), scores(t)
    with pytest.raises(ValueError, match="same model"):
        compare(r, t, rs, ts.assign(model_version="other"), None, 100, 0.5)
    with pytest.raises(ValueError, match="chronological"):
        compare(t, r, ts, rs, None, 100, 0.5)
    with pytest.raises(ValueError, match="match cohort"):
        compare(r, t, rs, ts.iloc[1:], None, 100, 0.5)
    with pytest.raises(ValueError, match="Invalid calibrated"):
        compare(r, t, rs, ts.assign(risk_score=5.0), None, 100, 0.5)
    ledger = events.iloc[:60][["transaction_id", "Class"]].assign(label_available_second=0)
    with pytest.raises(ValueError, match="before transaction"):
        compare(r, t, rs, ts, ledger, 100, 0.5)
    with pytest.raises(ValueError, match="Invalid outcome"):
        validate_ledger(pd.concat([ledger, ledger.head(1)]))
