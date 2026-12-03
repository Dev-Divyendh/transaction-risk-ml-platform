from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from risk_platform import experiment
from risk_platform.common import digest
from risk_platform.data import FEATURES, Source, ingest, normalize, partition


@pytest.fixture(scope="session")
def raw_fixture() -> pd.DataFrame:
    rng = np.random.default_rng(741)
    n = 2000
    y = (np.arange(n) % 13 == 2).astype(int)
    raw = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    raw["V1"] = 4 * y + rng.normal(0, 1, n)
    raw["V2"] = -3 * y + rng.normal(0, 1, n)
    raw["Amount"] = rng.uniform(0, 200, n)
    raw["Time"] = np.arange(n) // 3
    raw["Class"] = y
    return raw


@pytest.fixture
def events(raw_fixture: pd.DataFrame) -> pd.DataFrame:
    return normalize(raw_fixture)[0]


@pytest.fixture(scope="session")
def lab(tmp_path_factory: pytest.TempPathFactory, raw_fixture: pd.DataFrame) -> Path:
    root = tmp_path_factory.mktemp("risk-integration")
    src = root / "fixture.parquet"
    raw_fixture.to_parquet(src, index=False)
    ingest(root, src, Source("test fixture", src.as_uri(), digest(src), "fixture", "tests"))
    project = Path(__file__).resolve().parents[1]
    (root / "docs").mkdir()
    for name in ("docs/problem-and-protocol.md", "uv.lock"):
        shutil.copyfile(project / name, root / name)
    reads: list[str] = []

    def guard(where: Path, name: str) -> pd.DataFrame:
        reads.append(name)
        assert name != "test", "Training opened test"
        return partition(where, name)

    with patch.object(experiment, "partition", side_effect=guard):
        experiment.train(root)
    assert reads == ["train", "validation"]
    with patch.object(experiment, "partition", wraps=partition) as access:
        first = experiment.evaluate(root)
        assert experiment.evaluate(root) == first
        access.assert_called_once_with(root, "test")
    return root
