from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
from typing import Any


def json_safe(value: Any) -> Any:
    """Recursively convert non-finite floats to None for strict JSON output."""

    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value
