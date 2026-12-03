"""Exercise the installed CLI and HTTP over a temporary loopback port."""

from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from tempfile import TemporaryFile
from typing import cast

import numpy as np
import pandas as pd

from risk_platform.batch import batch
from risk_platform.common import Doc


def request(url: str, payload: object | None = None) -> tuple[int, Doc]:
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as res:
            return int(res.status), cast(Doc, json.load(res))
    except urllib.error.HTTPError as error:
        return error.code, cast(Doc, json.load(error))


def smoke(root: Path) -> Doc:
    source = root / "artifacts/release/example-input.parquet"
    frame = pd.read_parquet(source)
    expected = pd.read_csv(root / batch(root, source)["output"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    base = f"http://127.0.0.1:{port}"
    with TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen(
            ["risk", "--root", str(root), "serve", "--port", str(port)], stdout=log, stderr=log
        )
        try:
            deadline = time.monotonic() + 45
            while True:
                try:
                    status, health = request(base + "/health")
                    break
                except urllib.error.URLError:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        log.seek(0)
                        raise RuntimeError(log.read()) from None
                    time.sleep(0.1)
            assert status == 200 and health["model_version"] == expected["model_version"].iloc[0]
            scores: list[float] = []
            for i, row in enumerate(frame.to_dict(orient="records")):
                code, item = request(base + "/score", row)
                assert (
                    code == 200
                    and item["decision"] == expected["decision"].iloc[i]
                    and item["transaction_id"] == expected["transaction_id"].iloc[i]
                )
                assert item["model_version"] == health["model_version"]
                scores.append(item["risk_score"])
            delta = float(
                np.max(
                    np.abs(np.array(scores) - np.asarray(expected["risk_score"], dtype=np.float64))
                )
            )
            assert delta < 1e-12
            bad, _ = request(base + "/score", {**frame.iloc[0].to_dict(), "Class": 1})
            assert bad == 422
            return {
                "health_http": status,
                "accepted_transactions": len(scores),
                "decision_and_id_matches": len(scores),
                "max_abs_probability_delta_vs_csv": delta,
                "extra_target_http": bad,
                "model_version": health["model_version"],
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    print(json.dumps(smoke(Path.cwd()), indent=2))
