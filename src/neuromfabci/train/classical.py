from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class ClassicalMetrics:
    accuracy: float
    balanced_accuracy: float
    cohen_kappa: float
    macro_f1: float
    confusion_matrix: list[list[int]]

    def to_dict(self) -> dict:
        return asdict(self)


def fit_csp_lda(
    train_loader: DataLoader,
    *,
    n_components: int = 6,
    random_state: int = 1,
) -> Pipeline:
    x_train, y_train = dataloader_to_numpy(train_loader)
    csp = CSP(n_components=n_components, reg=None, log=True, norm_trace=False)
    lda = LinearDiscriminantAnalysis()
    pipeline = Pipeline([("csp", csp), ("lda", lda)])
    pipeline.fit(x_train, y_train)
    return pipeline


def evaluate_classical(model: Pipeline, dataloader: DataLoader) -> ClassicalMetrics:
    x, y = dataloader_to_numpy(dataloader)
    predictions = model.predict(x)
    labels = sorted(set(y.astype(int).tolist()) | set(predictions.astype(int).tolist()))
    return ClassicalMetrics(
        accuracy=float(accuracy_score(y, predictions)),
        balanced_accuracy=float(balanced_accuracy_score(y, predictions)),
        cohen_kappa=float(cohen_kappa_score(y, predictions, labels=labels)),
        macro_f1=float(f1_score(y, predictions, labels=labels, average="macro", zero_division=0)),
        confusion_matrix=confusion_matrix(y, predictions, labels=labels).astype(int).tolist(),
    )


def dataloader_to_numpy(dataloader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for batch in dataloader:
        x, y = batch[:2]
        x_np = x.detach().cpu().numpy().astype(np.float64)
        if x_np.ndim == 4 and x_np.shape[1] == 1:
            x_np = x_np[:, 0]
        xs.append(x_np)
        ys.append(y.detach().cpu().numpy().astype(int))
    if not xs:
        raise ValueError("Cannot convert an empty dataloader.")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)
