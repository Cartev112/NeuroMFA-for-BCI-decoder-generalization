import torch
from torch import nn

from neuromfabci.graphs import build_weight_nin


def test_weight_graph_handles_grouped_convolution() -> None:
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=(1, 3), padding=(0, 1), bias=False),
        nn.Conv2d(4, 8, kernel_size=(2, 1), groups=4, bias=False),
        nn.Flatten(),
        nn.Linear(8 * 1 * 5, 2),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.1)

    graph = build_weight_nin(model, include_inputs=True)

    assert graph.number_of_nodes() == 1 + 4 + 8 + 2
    assert graph.number_of_edges() > 0
    assert all(data["distance"] > 0 for _, _, data in graph.edges(data=True))


def test_weight_graph_can_exclude_input_nodes_for_deep_model() -> None:
    model = nn.Sequential(
        nn.Conv1d(3, 5, kernel_size=3, bias=False),
        nn.Conv1d(5, 7, kernel_size=3, bias=False),
    )
    graph = build_weight_nin(model, include_inputs=False)

    assert graph.number_of_nodes() == 5 + 7
    assert graph.number_of_edges() == 5 * 7
