from typing import Any

import numpy as np
from numpy.typing import NDArray

class RandomForestClassifier:
    feature_importances_: NDArray[np.float64]
    def __init__(
        self,
        *,
        n_estimators: int = ...,
        max_depth: int | None = ...,
        min_samples_leaf: int = ...,
        max_samples: float | None = ...,
        max_features: str = ...,
        class_weight: str | None = ...,
        n_jobs: int | None = ...,
        random_state: int | None = ...,
    ) -> None: ...
    def get_params(self, deep: bool = ...) -> dict[str, Any]: ...
