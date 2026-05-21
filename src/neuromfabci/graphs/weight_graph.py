from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class LayerSpec:
    """Supported trainable layer metadata used during graph extraction."""

    name: str
    module: nn.Module
    kind: str
    out_units: int
    in_units: int


def _supported_layers(model: nn.Module) -> list[LayerSpec]:
    layers: list[LayerSpec] = []
    for name, module in model.named_modules():
        if name == "":
            continue
        if isinstance(module, (nn.Conv1d, nn.Conv2d)):
            layers.append(
                LayerSpec(
                    name=name,
                    module=module,
                    kind="conv",
                    out_units=int(module.out_channels),
                    in_units=int(module.in_channels),
                )
            )
        elif isinstance(module, nn.Linear):
            layers.append(
                LayerSpec(
                    name=name,
                    module=module,
                    kind="linear",
                    out_units=int(module.out_features),
                    in_units=int(module.in_features),
                )
            )
    return layers


def _node_id(layer_name: str, unit_idx: int) -> str:
    return f"{layer_name}:{unit_idx}"


def _input_node_id(unit_idx: int) -> str:
    return f"input:{unit_idx}"


def _conv_strengths(layer: nn.modules.conv._ConvNd) -> np.ndarray:
    weight = layer.weight.detach().abs().cpu().numpy()
    out_channels = int(layer.out_channels)
    in_channels = int(layer.in_channels)
    groups = int(layer.groups)
    in_per_group = in_channels // groups
    out_per_group = out_channels // groups

    strengths = np.zeros((out_channels, in_channels), dtype=np.float64)
    reduced = weight.reshape(out_channels, in_per_group, -1).mean(axis=2)
    for group_idx in range(groups):
        out_start = group_idx * out_per_group
        in_start = group_idx * in_per_group
        strengths[
            out_start : out_start + out_per_group,
            in_start : in_start + in_per_group,
        ] = reduced[out_start : out_start + out_per_group]
    return strengths


def _linear_strengths(layer: nn.Linear, previous_units: int | None) -> np.ndarray:
    weight = layer.weight.detach().abs().cpu().numpy()
    if previous_units and previous_units > 0 and weight.shape[1] % previous_units == 0:
        return weight.reshape(weight.shape[0], previous_units, -1).mean(axis=2)
    return weight


def _layer_strengths(layer: LayerSpec, previous_units: int | None) -> np.ndarray:
    if layer.kind == "conv":
        return _conv_strengths(layer.module)  # type: ignore[arg-type]
    if layer.kind == "linear":
        return _linear_strengths(layer.module, previous_units)  # type: ignore[arg-type]
    raise TypeError(f"Unsupported layer kind: {layer.kind}")


def _normalized_distances(strengths: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    positive = strengths[strengths > 0.0]
    scale = float(np.median(positive)) if positive.size else 1.0
    normalized = strengths / (scale + epsilon)
    distances = np.where(normalized > 0.0, 1.0 / (normalized + epsilon), np.inf)
    return normalized, distances


def build_weight_nin(
    model: nn.Module,
    *,
    include_inputs: bool = False,
    include_outputs: bool = True,
    epsilon: float = 1e-8,
) -> nx.DiGraph:
    """Convert supported PyTorch layers into a filter-level neuron-interaction graph.

    Nodes are layer channels/filters for convolutional layers and units for linear
    layers. Edges connect adjacent supported layers using layer-wise normalized
    absolute weight strengths. Stronger edges receive shorter distances.

    Grouped and depthwise convolutions keep only the connections that PyTorch
    actually permits, which is important for EEGNet-style architectures.
    """

    layers = _supported_layers(model)
    if not layers:
        raise ValueError("Model has no supported Conv1d, Conv2d, or Linear layers.")

    graph = nx.DiGraph()
    previous_layer: LayerSpec | None = None
    previous_nodes: list[str] | None = None

    for layer_index, layer in enumerate(layers):
        is_last = layer_index == len(layers) - 1
        if is_last and not include_outputs:
            break

        current_nodes = [_node_id(layer.name, idx) for idx in range(layer.out_units)]
        for node in current_nodes:
            graph.add_node(
                node,
                layer=layer.name,
                layer_index=layer_index,
                kind=layer.kind,
            )

        if previous_layer is None:
            if include_inputs:
                previous_nodes = [_input_node_id(idx) for idx in range(layer.in_units)]
                for node in previous_nodes:
                    graph.add_node(node, layer="input", layer_index=-1, kind="input")
            else:
                previous_nodes = None

        if previous_nodes:
            strengths = _layer_strengths(layer, len(previous_nodes))
            normalized, distances = _normalized_distances(strengths, epsilon)
            usable_inputs = min(len(previous_nodes), strengths.shape[1])
            for out_idx, target in enumerate(current_nodes):
                for in_idx in range(usable_inputs):
                    strength = float(normalized[out_idx, in_idx])
                    if strength <= 0.0 or not np.isfinite(distances[out_idx, in_idx]):
                        continue
                    graph.add_edge(
                        previous_nodes[in_idx],
                        target,
                        strength=strength,
                        raw_strength=float(strengths[out_idx, in_idx]),
                        distance=float(distances[out_idx, in_idx]),
                    )

        previous_layer = layer
        previous_nodes = current_nodes

    if graph.number_of_edges() == 0:
        raise ValueError("Weight graph has no edges. Try include_inputs=True or a deeper model.")
    return graph


def graph_edge_distances(graph: nx.Graph) -> Iterable[float]:
    for _, _, data in graph.edges(data=True):
        yield float(data.get("distance", 1.0))
