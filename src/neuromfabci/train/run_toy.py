from __future__ import annotations

import json

from neuromfabci.graphs import build_weight_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.utils import json_safe


def main() -> None:
    model = build_model(ModelConfig(name="tiny", n_channels=22, n_outputs=4, n_times=400))
    graph = build_weight_nin(model, include_inputs=True, include_outputs=True)
    metrics = compute_neuromfa_metrics(graph, symmetrize=True)
    payload = {
        "n_nodes": metrics.n_nodes,
        "n_edges": metrics.n_edges,
        "spectrum_width": metrics.spectrum_width,
        "alpha_peak": metrics.alpha_peak,
        "mean_r2": metrics.mean_r2,
    }
    print(json.dumps(json_safe(payload), allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
