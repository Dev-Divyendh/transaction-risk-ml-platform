from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .batch import score_frame
from .experiment import load_model, load_release


class Transaction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    transaction_id: Annotated[str, StringConstraints(min_length=1, pattern=r"\S")]
    Time: Annotated[int, Field(ge=0)]
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: Annotated[float, Field(ge=0)]


class Score(BaseModel):
    transaction_id: str
    risk_score: Annotated[float, Field(ge=0, le=1)]
    decision: Literal["approve", "manual_review", "high_risk"]
    model_version: str


def create_app(root: Path) -> FastAPI:
    release = load_release(root)
    model = load_model(root)
    app = FastAPI(title="Temporal Transaction Risk", version=release["model_version"])

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ready", "model_version": release["model_version"]}

    @app.post("/score")
    def score(transaction: Transaction) -> Score:
        rows = score_frame(pd.DataFrame([transaction.model_dump()]), model, release)
        return Score.model_validate(rows.iloc[0].to_dict())

    return app
