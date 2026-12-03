from __future__ import annotations

import shutil
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    Doc,
    Labels,
    digest,
    hashes,
    locked,
    publish_dir,
    read_json,
    utc_now,
    verify,
    write_json,
)

FEATURES = [*(f"V{i}" for i in range(1, 29)), "Amount"]
INPUT = ["transaction_id", "Time", *FEATURES]
TARGET = "Class"
SCHEMA = "creditcard-v1-time-grouped-v1"


@dataclass(frozen=True)
class Source:
    name: str = "OpenML creditcard v1 (1597)"
    url: str = "https://data.openml.org/datasets/0000/1597/dataset_1597.pq"
    sha256: str = "b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d"
    licence: str = "Public (OpenML licence field)"
    authors: str = "Worldline and ULB Machine Learning Group; Dal Pozzolo, Caelen, Bontempi"


def require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    actual = list(frame.columns)
    if len(set(actual)) != len(actual) or set(actual) != set(columns):
        raise ValueError(
            f"Schema mismatch: missing={sorted(set(columns) - set(actual))}, unexpected={sorted(set(actual) - set(columns))}"
        )
    if frame.empty:
        raise ValueError("No input rows")


def quality(frame: pd.DataFrame) -> Doc:
    missing = {c: int(frame[c].isna().sum()) for c in frame.columns}
    invalid: dict[str, int] = {}
    for col in ["Time", *FEATURES]:
        v = np.asarray(pd.to_numeric(frame[col], errors="coerce"), dtype=np.float64)
        bad = np.isinf(v) | (np.isnan(v) & np.asarray(frame[col].notna(), dtype=bool))
        if col in {"Time", "Amount"}:
            bad |= v < 0
        if col == "Time":
            bad |= np.isfinite(v) & (v != np.floor(v))
        invalid[col] = int(np.count_nonzero(bad))
    ids = frame["transaction_id"]
    return {
        "rows": len(frame),
        "missing": missing,
        "invalid_ranges_or_values": invalid,
        "duplicate_ids": int(ids.duplicated().sum()),
        "invalid_ids": int((~ids.map(lambda x: isinstance(x, str) and bool(x.strip()))).sum()),
        "out_of_order_steps": int((pd.to_numeric(frame["Time"], errors="coerce").diff() < 0).sum()),
        "unseen_categories": {},
        "categorical_feature_count": 0,
    }


def check_inputs(frame: pd.DataFrame, *, labeled: bool = False, ordered: bool = False) -> Doc:
    require_columns(frame, [*INPUT, TARGET] if labeled else INPUT)
    for col in ["Time", *FEATURES]:
        if frame[col].dtype.kind not in "iuf":
            raise ValueError(f"{col} must be real numeric")
    if labeled and (frame[TARGET].dtype.kind not in "iu" or not frame[TARGET].isin([0, 1]).all()):
        raise ValueError("Class must contain only binary integers")
    q = quality(frame)
    if (
        sum(q["missing"].values())
        or sum(q["invalid_ranges_or_values"].values())
        or q["duplicate_ids"]
        or q["invalid_ids"]
    ):
        raise ValueError("Nulls, invalid values or duplicate identifiers violate the contract")
    if ordered and q["out_of_order_steps"]:
        raise ValueError("Event times are out of order")
    return q


def labels(frame: pd.DataFrame) -> Labels:
    return np.asarray(frame[TARGET], dtype=np.int64)


def cut(frame: pd.DataFrame, fraction: float) -> int:
    times = np.asarray(frame["Time"], dtype=np.int64)
    if not 0 < fraction < 1 or len(times) < 2 or np.any(times[1:] < times[:-1]):
        raise ValueError("Expected ordered times and a fraction in (0,1)")
    boundary = times.item(int(len(times) * fraction))
    idx = int(np.count_nonzero(times < boundary))
    if idx == 0 or idx == len(times):
        raise ValueError("Timestamp groups leave an empty partition")
    return idx


def windows(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    a, b = cut(frame, 0.6), cut(frame, 0.8)
    if a >= b:
        raise ValueError("Empty validation period")
    return {"train": frame.iloc[:a], "validation": frame.iloc[a:b], "test": frame.iloc[b:]}


def bounds(frame: pd.DataFrame) -> dict[str, int]:
    return {
        "rows": len(frame),
        "first_second": int(frame["Time"].iloc[0]),
        "last_second": int(frame["Time"].iloc[-1]),
    }


def normalize(raw: pd.DataFrame) -> tuple[pd.DataFrame, Doc]:
    require_columns(raw, ["Time", *FEATURES, TARGET])
    frame = raw.copy()
    target = frame[TARGET].astype("string")
    if target.isna().any() or not target.isin(["0", "1"]).all():
        raise ValueError("Invalid OpenML Class")
    frame[TARGET] = target.astype("int8")
    frame.insert(0, "transaction_id", [f"om1597-{n:06d}" for n in range(len(frame))])
    q = check_inputs(frame, labeled=True)
    frame["Time"] = frame["Time"].astype("int64")
    q["identical_source_records_beyond_first"] = int(
        frame.drop(columns="transaction_id").duplicated().sum()
    )
    q["invalid_target_values"] = 0
    return frame, q


def ingest(root: Path, source_path: Path | None = None, source: Source = Source()) -> Doc:
    data = root / "data"
    version = f"{SCHEMA}-{source.sha256[:16]}"
    raw, valid, cur = (
        data / "raw" / source.sha256,
        data / "validated" / version,
        data / "curated" / version,
    )
    with locked(data / "ingest.lock"):
        if source_path is not None and digest(source_path) != source.sha256:
            raise ValueError("Raw bytes do not match the pinned SHA-256")
        if not raw.exists():
            with publish_dir(raw) as stage:
                dest = stage / "source.parquet"
                if source_path is None:
                    with (
                        urllib.request.urlopen(source.url, timeout=90) as response,
                        dest.open("wb") as out,
                    ):
                        shutil.copyfileobj(response, out)
                else:
                    shutil.copyfile(source_path, dest)
                if digest(dest) != source.sha256:
                    raise ValueError("Raw bytes do not match the pinned SHA-256")
                write_json(
                    stage / "metadata.json",
                    {**asdict(source), "bytes": dest.stat().st_size, "obtained_utc": utc_now()},
                )
                dest.chmod(0o444)
        verify(raw, {"source.parquet": source.sha256})
        if not valid.exists():
            frame, q = normalize(pd.read_parquet(raw / "source.parquet"))
            with publish_dir(valid) as stage:
                frame.to_parquet(stage / "transactions.parquet", index=False)
                write_json(
                    stage / "manifest.json",
                    {
                        "dataset_version": version,
                        "raw_sha256": source.sha256,
                        "quality": q,
                        "created_utc": utc_now(),
                        "hashes": hashes(stage),
                    },
                )
        verify(valid, read_json(valid / "manifest.json")["hashes"])
        if not cur.exists():
            frame = pd.read_parquet(valid / "transactions.parquet").sort_values(
                "Time", kind="stable"
            )
            with publish_dir(cur) as stage:
                split: Doc = {}
                for name, part in windows(frame).items():
                    part[[*INPUT, TARGET]].to_parquet(stage / f"{name}.parquet", index=False)
                    split[name] = bounds(part)
                write_json(
                    stage / "manifest.json",
                    {
                        "dataset_version": version,
                        "raw_sha256": source.sha256,
                        "features": FEATURES,
                        "split": split,
                        "created_utc": utc_now(),
                        "hashes": hashes(stage),
                    },
                )
        m = read_json(cur / "manifest.json")
        verify(cur, m["hashes"])
        pointer = {"dataset_version": version, "raw_sha256": source.sha256}
        if not (data / "CURRENT.json").exists() or read_json(data / "CURRENT.json") != pointer:
            write_json(data / "CURRENT.json", pointer)
        return m


def dataset(root: Path) -> Path:
    return root / "data/curated" / read_json(root / "data/CURRENT.json")["dataset_version"]


def partition(root: Path, name: str, columns: list[str] | None = None) -> pd.DataFrame:
    d = dataset(root)
    file = f"{name}.parquet"
    verify(d, {file: read_json(d / "manifest.json")["hashes"][file]})
    return pd.read_parquet(d / file, columns=columns)
