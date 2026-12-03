import numpy as np
import pandas as pd
from numpy.typing import NDArray

class ModelSignature: ...

def infer_signature(
    model_input: pd.DataFrame, model_output: NDArray[np.float64]
) -> ModelSignature: ...
