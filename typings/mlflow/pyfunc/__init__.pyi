import numpy as np
import pandas as pd
from numpy.typing import NDArray

class PyFuncModel:
    def predict(self, data: pd.DataFrame) -> NDArray[np.float64]: ...

def load_model(model_uri: str) -> PyFuncModel: ...
