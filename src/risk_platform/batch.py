from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .common import (
    Doc,
    digest,
    fingerprint,
    hashes,
    locked,
    publish_dir,
    read_json,
    utc_now,
    verify,
    write_json,
)
from .data import FEATURES, check_inputs
from .experiment import load_model, load_release
from .metrics import decisions
from .models import RiskModel


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype={"transaction_id": "string"})
    raise ValueError("Expected .csv or .parquet")


def score_frame(frame: pd.DataFrame, model: RiskModel, release: Doc) -> pd.DataFrame:
    check_inputs(frame)
    p = model.predict(frame[FEATURES])
    rule = release["policy"]
    return pd.DataFrame(
        {
            "transaction_id": frame["transaction_id"],
            "risk_score": p,
            "decision": decisions(p, rule["cost_threshold"], rule["high_threshold"]),
            "model_version": release["model_version"],
        }
    )


def batch(root: Path, path: Path) -> Doc:
    release = load_release(root)
    sha = digest(path)
    key = fingerprint(
        {"input_sha256": sha, "model_version": release["model_version"], "contract": "score-v1"}
    )
    dest = root / "artifacts/batches" / key
    with locked(dest.parent / f"{key}.lock"):
        if dest.exists():
            out = read_json(dest / "audit.json")
            verify(dest, out["hashes"])
            return out
        with publish_dir(dest) as stage:
            snapshot = stage / ("input" + path.suffix)
            shutil.copyfile(path, snapshot)
            if digest(snapshot) != sha:
                raise ValueError("Input changed during snapshot")
            scored = score_frame(read_frame(snapshot), load_model(root), release)
            scored.to_csv(stage / "scores.csv", index=False)
            snapshot.unlink()
            out = {
                "batch_id": key,
                "input_sha256": sha,
                "model_version": release["model_version"],
                "created_utc": utc_now(),
                "rows": len(scored),
                "output": str((dest / "scores.csv").relative_to(root)),
                "hashes": hashes(stage),
            }
            write_json(stage / "audit.json", out)
        return out
