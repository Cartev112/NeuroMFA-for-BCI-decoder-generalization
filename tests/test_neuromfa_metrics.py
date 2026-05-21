import math

from neuromfabci.graphs import build_weight_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics


def test_compute_neuromfa_metrics_on_tiny_model() -> None:
    model = build_model(ModelConfig(name="tiny", n_channels=4, n_outputs=2, n_times=64))
    graph = build_weight_nin(model, include_inputs=True)

    metrics = compute_neuromfa_metrics(
        graph,
        q_values=[-2, -1, 0, 1, 2],
        radius_quantiles=[0.2, 0.4, 0.6, 0.8],
        symmetrize=True,
    )

    assert metrics.n_nodes == graph.number_of_nodes()
    assert metrics.n_edges == graph.number_of_edges()
    assert len(metrics.tau) == 5
    assert math.isfinite(metrics.spectrum_width)
    assert math.isfinite(metrics.mean_r2)
