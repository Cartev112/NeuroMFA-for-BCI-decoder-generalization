from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class EvaluationMetrics:
    loss: float
    accuracy: float
    balanced_accuracy: float
    cohen_kappa: float
    macro_f1: float
    prediction_entropy: float
    confusion_matrix: list[list[int]]

    def to_dict(self) -> dict:
        return asdict(self)


def prediction_entropy(logits: torch.Tensor) -> float:
    probabilities = torch.softmax(logits, dim=1).clamp_min(1e-8)
    entropy = -(probabilities * probabilities.log()).sum(dim=1)
    return float(entropy.mean().detach().cpu())


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    criterion: nn.Module | None = None,
    device: str | torch.device = "cpu",
) -> EvaluationMetrics:
    model.eval()
    criterion = criterion or nn.CrossEntropyLoss()
    losses: list[float] = []
    entropies: list[float] = []
    predictions: list[int] = []
    targets: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            x, y = _batch_xy(batch)
            x = x.to(device=device, dtype=torch.float32)
            y = y.to(device=device, dtype=torch.long)
            logits = model(x)
            loss = criterion(logits, y)
            losses.append(float(loss.detach().cpu()))
            entropies.append(prediction_entropy(logits))
            predictions.extend(logits.argmax(dim=1).detach().cpu().numpy().astype(int).tolist())
            targets.extend(y.detach().cpu().numpy().astype(int).tolist())

    if not targets:
        raise ValueError("Cannot evaluate on an empty dataloader.")

    target_array = np.asarray(targets)
    prediction_array = np.asarray(predictions)
    labels = sorted(set(targets) | set(predictions))
    accuracy = float((target_array == prediction_array).mean())
    return EvaluationMetrics(
        loss=float(np.mean(losses)),
        accuracy=accuracy,
        balanced_accuracy=float(balanced_accuracy_score(target_array, prediction_array)),
        cohen_kappa=float(cohen_kappa_score(target_array, prediction_array, labels=labels)),
        macro_f1=float(f1_score(target_array, prediction_array, labels=labels, average="macro", zero_division=0)),
        prediction_entropy=float(np.mean(entropies)),
        confusion_matrix=confusion_matrix(target_array, prediction_array, labels=labels).astype(int).tolist(),
    )


def _batch_xy(batch) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, (tuple, list)):
        return batch[0], batch[1]
    if isinstance(batch, dict):
        return batch["x"], batch["y"]
    raise TypeError(f"Unsupported batch type: {type(batch)!r}")
