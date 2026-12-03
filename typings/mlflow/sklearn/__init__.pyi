import pandas as pd
from mlflow.models import ModelSignature

def log_model(
    sk_model: object,
    artifact_path: str,
    *,
    code_paths: list[str],
    signature: ModelSignature,
    input_example: pd.DataFrame,
    pip_requirements: list[str],
) -> object: ...
