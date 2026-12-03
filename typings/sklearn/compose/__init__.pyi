from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

class ColumnTransformer:
    named_transformers_: dict[str, Pipeline]
    def __init__(
        self, transformers: Sequence[tuple[str, Pipeline, list[str]]], *, remainder: str = ...
    ) -> None: ...
    def fit_transform(self, X: pd.DataFrame) -> NDArray[np.float64]: ...
    def transform(self, X: pd.DataFrame) -> NDArray[np.float64]: ...
