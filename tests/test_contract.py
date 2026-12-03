from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risk_platform.common import digest
from risk_platform.data import (
    INPUT,
    Source,
    check_inputs,
    cut,
    ingest,
    normalize,
    partition,
    windows,
)


@pytest.mark.parametrize(
    ("column", "bad"),
    [
        ("Amount", -1.0),
        ("V2", np.inf),
        ("V3", np.nan),
        ("Time", -1.0),
        ("Time", 0.5),
        ("transaction_id", ""),
    ],
)
def test_invalid_values(events: pd.DataFrame, column: str, bad: str | float) -> None:
    frame = events[INPUT].head(5).copy()
    if column == "Time":
        frame["Time"] = frame["Time"].astype(float)
    frame.loc[frame.index[0], column] = bad
    with pytest.raises(ValueError):
        check_inputs(frame)


@pytest.mark.parametrize(
    "col", ["Class", "investigation_result", "chargeback_date", "future_velocity"]
)
def test_leakage_field_rejection(events: pd.DataFrame, col: str) -> None:
    frame = events[INPUT].copy()
    frame[col] = 1
    with pytest.raises(ValueError, match="unexpected"):
        check_inputs(frame)


def test_invalid_labels_and_types(raw_fixture: pd.DataFrame, events: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Class"):
        normalize(raw_fixture.assign(Class=2))
    with pytest.raises(ValueError, match="binary"):
        check_inputs(events.assign(Class=3), labeled=True)
    with pytest.raises(ValueError, match="numeric"):
        check_inputs(events[INPUT].assign(Amount="4"))


def test_missing_duplicate_order_empty(events: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing"):
        check_inputs(events[INPUT].drop(columns="V2"))
    with pytest.raises(ValueError, match="duplicate"):
        check_inputs(pd.concat([events[INPUT], events[INPUT].head(1)]))
    with pytest.raises(ValueError, match="order"):
        check_inputs(events[INPUT].iloc[::-1], ordered=True)
    with pytest.raises(ValueError, match="No input"):
        check_inputs(events[INPUT].iloc[:0])


def test_temporal_split_and_ties(events: pd.DataFrame) -> None:
    a, b, c = windows(events).values()
    assert len(a) + len(b) + len(c) == len(events)
    assert a["Time"].max() < b["Time"].min() <= b["Time"].max() < c["Time"].min()
    assert not set(a["transaction_id"]) & set(c["transaction_id"])
    with pytest.raises(ValueError):
        cut(events.iloc[::-1], 0.5)
    with pytest.raises(ValueError):
        cut(events.assign(Time=1), 0.5)


def test_idempotent_concurrent_ingestion_and_corruption(
    tmp_path: Path, raw_fixture: pd.DataFrame
) -> None:
    path = tmp_path / "fixture.parquet"
    raw_fixture.iloc[::-1].to_parquet(path, index=False)
    source = Source("fixture", path.as_uri(), digest(path), "fixture", "tests")

    def run(_: int) -> str:
        return ingest(tmp_path, path, source)["dataset_version"]

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, [0, 1])
    assert a == b
    pointer = tmp_path / "data/CURRENT.json"
    before = pointer.stat().st_mtime_ns
    assert ingest(tmp_path, path, source) == ingest(tmp_path, path, source)
    assert pointer.stat().st_mtime_ns == before
    assert partition(tmp_path, "train")["Time"].is_monotonic_increasing
    assert len(list((tmp_path / "data/curated").iterdir())) == 1
    assert (tmp_path / "data/raw" / source.sha256 / "source.parquet").stat().st_mode & 0o222 == 0
    with (tmp_path / "data/curated" / a / "train.parquet").open("ab") as out:
        out.write(b"corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        ingest(tmp_path, path, source)


def test_failed_download_hash_is_atomic(tmp_path: Path, raw_fixture: pd.DataFrame) -> None:
    p = tmp_path / "fixture.parquet"
    raw_fixture.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="pinned"):
        ingest(tmp_path, None, Source("fixture", p.as_uri(), "f" * 64, "fixture", "tests"))
    assert not (tmp_path / "data/CURRENT.json").exists()
    assert list((tmp_path / "data/raw").iterdir()) == []
