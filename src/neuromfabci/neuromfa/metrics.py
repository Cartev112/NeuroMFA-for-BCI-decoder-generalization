from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class NeuroMFAMetrics:
    q_values: list[float]
    radii: list[float]
    tau: list[float]
    alpha: list[float]
    f_alpha: list[float]
    r2_by_q: list[float]
    spectrum_width: float
    alpha_peak: float
    asymmetry: float
    mean_r2: float
    n_nodes: int
    n_edges: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _distance_matrix(graph: nx.Graph, weight: str) -> tuple[list[str], np.ndarray]:
    nodes = list(graph.nodes())
    index = {node: idx for idx, node in enumerate(nodes)}
    distances = np.full((len(nodes), len(nodes)), np.inf, dtype=np.float64)
    np.fill_diagonal(distances, 0.0)

    for source, lengths in nx.all_pairs_dijkstra_path_length(graph, weight=weight):
        source_idx = index[source]
        for target, value in lengths.items():
            distances[source_idx, index[target]] = float(value)
    return nodes, distances


def _default_radii(distances: np.ndarray, quantiles: Sequence[float]) -> np.ndarray:
    finite = distances[np.isfinite(distances) & (distances > 0.0)]
    if finite.size == 0:
        raise ValueError("Graph has no finite positive shortest-path distances.")
    radii = np.quantile(finite, np.asarray(quantiles, dtype=np.float64))
    return np.unique(radii[radii > 0.0])


def _partition_for_radius(distances: np.ndarray, radius: float) -> np.ndarray:
    masses = (distances <= radius).sum(axis=1).astype(np.float64)
    return masses / max(distances.shape[0], 1)


def _safe_partition_sum(probabilities: np.ndarray, q: float, epsilon: float) -> float:
    probabilities = np.clip(probabilities, epsilon, 1.0)
    if abs(q - 1.0) < epsilon:
        # Entropy-like stabilization near q=1.
        return float(np.exp(np.sum(probabilities * np.log(probabilities + epsilon))))
    return float(np.sum(probabilities**q))


def _linear_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 2:
        return float("nan"), float("nan")
    xv = x[valid]
    yv = y[valid]
    slope, intercept = np.polyfit(xv, yv, 1)
    predicted = slope * xv + intercept
    ss_res = float(np.sum((yv - predicted) ** 2))
    ss_tot = float(np.sum((yv - yv.mean()) ** 2))
    r2 = 1.0 if ss_tot == 0.0 else 1.0 - (ss_res / ss_tot)
    return float(slope), float(r2)


def compute_neuromfa_metrics(
    graph: nx.Graph,
    *,
    q_values: Sequence[float] | None = None,
    radius_quantiles: Sequence[float] | None = None,
    weight: str = "distance",
    symmetrize: bool = False,
    epsilon: float = 1e-8,
) -> NeuroMFAMetrics:
    """Compute NeuroMFA-style multifractal metrics for a weighted graph.

    The implementation follows the project plan: shortest-path neighborhoods,
    radius-quantile box growing, partition functions over q-values, log-log
    mass-exponent fits, then a finite-difference Legendre transform.
    """

    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise ValueError("Graph must contain at least one node and one edge.")

    work_graph = graph.to_undirected() if symmetrize else graph
    q_array = np.asarray(q_values if q_values is not None else [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5], dtype=np.float64)
    quantiles = radius_quantiles if radius_quantiles is not None else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    _, distances = _distance_matrix(work_graph, weight)
    radii = _default_radii(distances, quantiles)
    if radii.size < 2:
        raise ValueError("Need at least two distinct radius values for log-log fitting.")

    log_radii = np.log(radii + epsilon)
    tau: list[float] = []
    r2_values: list[float] = []

    for q in q_array:
        z_values = []
        for radius in radii:
            probabilities = _partition_for_radius(distances, float(radius))
            z_values.append(_safe_partition_sum(probabilities, float(q), epsilon))
        log_z = np.log(np.asarray(z_values, dtype=np.float64) + epsilon)
        slope, r2 = _linear_fit(log_radii, log_z)
        tau.append(slope)
        r2_values.append(r2)

    tau_array = np.asarray(tau, dtype=np.float64)
    alpha = np.gradient(tau_array, q_array)
    f_alpha = q_array * alpha - tau_array

    finite_alpha = alpha[np.isfinite(alpha)]
    if finite_alpha.size == 0:
        spectrum_width = float("nan")
    else:
        spectrum_width = float(np.nanmax(finite_alpha) - np.nanmin(finite_alpha))

    finite_f = np.where(np.isfinite(f_alpha), f_alpha, -np.inf)
    peak_idx = int(np.argmax(finite_f))
    alpha_peak = float(alpha[peak_idx])
    alpha_left = float(np.nanmin(alpha[: peak_idx + 1])) if peak_idx >= 0 else float("nan")
    alpha_right = float(np.nanmax(alpha[peak_idx:])) if peak_idx < len(alpha) else float("nan")
    denominator = alpha_right - alpha_peak
    asymmetry = float((alpha_peak - alpha_left) / denominator) if abs(denominator) > epsilon else float("nan")

    return NeuroMFAMetrics(
        q_values=q_array.astype(float).tolist(),
        radii=radii.astype(float).tolist(),
        tau=tau_array.astype(float).tolist(),
        alpha=alpha.astype(float).tolist(),
        f_alpha=f_alpha.astype(float).tolist(),
        r2_by_q=[float(value) for value in r2_values],
        spectrum_width=spectrum_width,
        alpha_peak=alpha_peak,
        asymmetry=asymmetry,
        mean_r2=float(np.nanmean(np.asarray(r2_values, dtype=np.float64))),
        n_nodes=graph.number_of_nodes(),
        n_edges=graph.number_of_edges(),
    )
