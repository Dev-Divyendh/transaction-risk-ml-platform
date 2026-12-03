from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

class LogisticRegression:
    coef_: NDArray[np.float64]
    intercept_: NDArray[np.float64]
    def __init__(
        self,
        *,
        C: float = ...,
        class_weight: str | None = ...,
        max_iter: int = ...,
        random_state: int | None = ...,
    ) -> None: ...
    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> Self: ...
    def predict_proba(self, X: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def get_params(self, deep: bool = ...) -> dict[str, Any]: ...
