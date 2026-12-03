import numpy as np
from numpy.typing import NDArray

class SimpleImputer:
    statistics_: NDArray[np.float64]
    def __init__(self, *, strategy: str = ...) -> None: ...
