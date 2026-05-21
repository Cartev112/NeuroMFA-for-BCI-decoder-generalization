import math

import torch
from torch.utils.data import DataLoader, TensorDataset

from neuromfabci.graphs import build_activation_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics


def test_activation_graph_builds_from_dataloader() -> None:
    model = build_model(ModelConfig(name="tiny", n_channels=4, n_outputs=2, n_times=64))
    x = torch.randn(16, 4, 64)
    y = torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)

    graph = build_activation_nin(model, loader, max_batches=2)
    metrics = compute_neuromfa_metrics(
        graph,
        q_values=[-2, -1, 0, 1, 2],
        radius_quantiles=[0.2, 0.4, 0.6, 0.8],
        symmetrize=True,
    )

    assert graph.number_of_nodes() == 8 + 16 + 2
    assert graph.number_of_edges() > 0
    assert math.isfinite(metrics.spectrum_width)


def test_activation_graph_supports_called_combined_conv_parent() -> None:
    class CombinedConv(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 2.0

    class UsesCombinedConv(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.combined = CombinedConv()
            self.classifier = torch.nn.Linear(3, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier(self.combined(x))

    model = UsesCombinedConv()
    x = torch.randn(12, 3)
    y = torch.randint(0, 2, (12,))
    loader = DataLoader(TensorDataset(x, y), batch_size=6)

    graph = build_activation_nin(model, loader, max_batches=2)

    assert graph.number_of_nodes() == 3 + 2
    assert graph.number_of_edges() > 0
