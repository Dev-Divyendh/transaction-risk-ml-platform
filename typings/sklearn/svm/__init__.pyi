from typing import Any

class LinearSVC:
    def __init__(
        self,
        *,
        C: float = ...,
        class_weight: str | None = ...,
        dual: str | bool = ...,
        max_iter: int = ...,
        random_state: int | None = ...,
    ) -> None: ...
    def get_params(self, deep: bool = ...) -> dict[str, Any]: ...
