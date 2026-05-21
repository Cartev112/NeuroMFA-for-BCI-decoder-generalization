from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

import networkx as nx
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def build_activation_nin(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    max_batches: int = 10,
    device: str | torch.device = "cpu",
    epsilon: float = 1e-8,
) -> nx.DiGraph:
    """Build a data-conditioned neuron-interaction graph from hidden activations.

    Each supported Conv/Linear layer contributes one node per output channel/unit.
    Edges connect adjacent supported layers, with edge strength defined as the
    absolute Pearson correlation between per-trial channel activations.
    """

    layers = _supported_named_layers(model)
    if len(layers) < 2:
        raise ValueError("Activation graph requires at least two supported layers.")

    activations: OrderedDict[str, list[np.ndarray]] = OrderedDict((name, []) for name, _ in layers)
    hooks = []
    for name, module in layers:
        hooks.append(module.register_forward_hook(_capture_activation(name, activations)))

    was_training = model.training
    model.eval()
    model.to(device)
    try:
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if batch_idx >= max_batches:
                    break
                x = batch[0] if isinstance(batch, (tuple, list)) else batch["x"]
                model(x.to(device=device, dtype=torch.float32))
    finally:
        for hook in hooks:
            hook.remove()
        if was_training:
            model.train()

    layer_matrices = {
        name: np.concatenate(values, axis=0)
        for name, values in activations.items()
        if values
    }
    if len(layer_matrices) < 2:
        raise ValueError("No activations were collected from the dataloader.")

    graph = nx.DiGraph()
    names = list(layer_matrices.keys())
    for layer_index, name in enumerate(names):
        for unit_idx in range(layer_matrices[name].shape[1]):
            graph.add_node(
                _node_id(name, unit_idx),
                layer=name,
                layer_index=layer_index,
                kind="activation",
            )

    for source_name, target_name in zip(names[:-1], names[1:]):
        strengths = _absolute_correlation(layer_matrices[source_name], layer_matrices[target_name])
        normalized, distances = _normalized_distances(strengths, epsilon)
        for source_idx in range(strengths.shape[0]):
            for target_idx in range(strengths.shape[1]):
                strength = float(normalized[source_idx, target_idx])
                if strength <= 0.0 or not np.isfinite(distances[source_idx, target_idx]):
                    continue
                graph.add_edge(
                    _node_id(source_name, source_idx),
                    _node_id(target_name, target_idx),
                    strength=strength,
                    raw_strength=float(strengths[source_idx, target_idx]),
                    distance=float(distances[source_idx, target_idx]),
                )

    if graph.number_of_edges() == 0:
        raise ValueError("Activation graph has no edges.")
    return graph


def _supported_named_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if name and (isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)) or module.__class__.__name__ == "CombinedConv")
    ]


def _capture_activation(name: str, activations: OrderedDict[str, list[np.ndarray]]):
    def hook(_module: nn.Module, _inputs, output: torch.Tensor) -> None:
        activations[name].append(_reduce_activation(output).detach().cpu().numpy())

    return hook


def _reduce_activation(output: torch.Tensor) -> torch.Tensor:
    if output.ndim == 2:
        return output
    if output.ndim < 2:
        raise ValueError(f"Unsupported activation shape: {tuple(output.shape)}")
    reduce_dims = tuple(range(2, output.ndim))
    return output.mean(dim=reduce_dims)


def _absolute_correlation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = _standardize(source)
    target = _standardize(target)
    denominator = max(source.shape[0] - 1, 1)
    return np.abs((source.T @ target) / denominator)


def _standardize(values: np.ndarray) -> np.ndarray:
    centered = values - values.mean(axis=0, keepdims=True)
    scale = values.std(axis=0, keepdims=True)
    return centered / np.where(scale > 0.0, scale, 1.0)


def _normalized_distances(strengths: np.ndarray, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    positive = strengths[strengths > 0.0]
    scale = float(np.median(positive)) if positive.size else 1.0
    normalized = strengths / (scale + epsilon)
    distances = np.where(normalized > 0.0, 1.0 / (normalized + epsilon), np.inf)
    return normalized, distances


def _node_id(layer_name: str, unit_idx: int) -> str:
    return f"{layer_name}:{unit_idx}"
