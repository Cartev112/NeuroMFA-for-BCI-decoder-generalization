from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from neuromfabci.graphs import build_weight_nin
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.train.checkpointing import should_checkpoint
from neuromfabci.train.evaluate import EvaluationMetrics, evaluate_model, _batch_xy
from neuromfabci.utils import json_safe


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    checkpoint_first_n_every_epoch: int = 20
    checkpoint_after_first_n_interval: int = 5
    seed: int = 1
    device: str = "cpu"
    output_dir: str = "results/pilot"
    compute_neuromfa: bool = True
    include_inputs_in_graph: bool = True


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train: dict
    validation: dict
    neuromfa: dict | None = None
    checkpoint_path: str | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_supervised(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: TrainingConfig | None = None,
) -> list[EpochRecord]:
    config = config or TrainingConfig()
    set_seed(config.seed)
    device = torch.device(config.device)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    output_dir = Path(config.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    records: list[EpochRecord] = []
    for epoch in range(1, config.max_epochs + 1):
        train_metrics = _train_one_epoch(model, train_loader, optimizer, criterion, device)
        validation_metrics = evaluate_model(model, validation_loader, criterion=criterion, device=device)

        checkpoint_path: str | None = None
        neuromfa_payload: dict | None = None
        if should_checkpoint(
            epoch,
            first_n_every_epoch=config.checkpoint_first_n_every_epoch,
            after_first_n_interval=config.checkpoint_after_first_n_interval,
        ):
            checkpoint_path = str(checkpoint_dir / f"epoch_{epoch:03d}.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train": train_metrics.to_dict(),
                    "validation": validation_metrics.to_dict(),
                },
                checkpoint_path,
            )
            if config.compute_neuromfa:
                graph = build_weight_nin(model.cpu(), include_inputs=config.include_inputs_in_graph)
                metrics = compute_neuromfa_metrics(graph, symmetrize=True)
                neuromfa_payload = metrics.to_dict()
                model.to(device)

        record = EpochRecord(
            epoch=epoch,
            train=train_metrics.to_dict(),
            validation=validation_metrics.to_dict(),
            neuromfa=neuromfa_payload,
            checkpoint_path=checkpoint_path,
        )
        records.append(record)
        _append_jsonl(output_dir / "metrics.jsonl", record)

    return records


def _train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> EvaluationMetrics:
    model.train()
    losses: list[float] = []
    predictions: list[int] = []
    targets: list[int] = []
    entropies: list[float] = []

    for batch in dataloader:
        x, y = _batch_xy(batch)
        x = x.to(device=device, dtype=torch.float32)
        y = y.to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        losses.append(float(loss.detach().cpu()))
        probabilities = torch.softmax(logits.detach(), dim=1).clamp_min(1e-8)
        entropies.append(float((-(probabilities * probabilities.log()).sum(dim=1)).mean().cpu()))
        predictions.extend(logits.argmax(dim=1).detach().cpu().numpy().astype(int).tolist())
        targets.extend(y.detach().cpu().numpy().astype(int).tolist())

    from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

    target_array = np.asarray(targets)
    prediction_array = np.asarray(predictions)
    labels = sorted(set(targets) | set(predictions))
    return EvaluationMetrics(
        loss=float(np.mean(losses)),
        accuracy=float((target_array == prediction_array).mean()),
        balanced_accuracy=float(balanced_accuracy_score(target_array, prediction_array)),
        cohen_kappa=float(cohen_kappa_score(target_array, prediction_array, labels=labels)),
        macro_f1=float(f1_score(target_array, prediction_array, labels=labels, average="macro", zero_division=0)),
        prediction_entropy=float(np.mean(entropies)),
        confusion_matrix=confusion_matrix(target_array, prediction_array, labels=labels).astype(int).tolist(),
    )


def _append_jsonl(path: Path, record: EpochRecord) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(_record_to_dict(record)), allow_nan=False, sort_keys=True) + "\n")


def _record_to_dict(record: EpochRecord) -> dict:
    return {
        "epoch": record.epoch,
        "train": record.train,
        "validation": record.validation,
        "neuromfa": record.neuromfa,
        "checkpoint_path": record.checkpoint_path,
    }
