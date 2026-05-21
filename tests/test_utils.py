import json
import math

from neuromfabci.utils import json_safe


def test_json_safe_replaces_nonfinite_floats() -> None:
    payload = {"ok": 1.0, "bad": math.nan, "nested": [math.inf, -math.inf]}
    safe = json_safe(payload)

    assert safe == {"ok": 1.0, "bad": None, "nested": [None, None]}
    json.dumps(safe, allow_nan=False)
