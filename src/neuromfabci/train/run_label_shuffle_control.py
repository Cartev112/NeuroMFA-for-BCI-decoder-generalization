from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from neuromfabci.data.bnci import build_bnci_cross_session_loaders
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.train.evaluate import evaluate_model
from neuromfabci.train.train import TrainingConfig, fit_supervised, set_seed
from neuromfabci.utils import json_safe


@dataclass(frozen=True)
class LabelShuffleInfo:
    seed: int
    n_samples: int
    original_label_counts: dict[int, int]
    shuffled_label_counts: dict[int, int]


class LabelShuffledDataset(Dataset):
    """Dataset wrapper that replaces labels with a fixed permutation."""

    def __init__(self, base: Dataset, *, seed: int):
        self.base = base
        labels = [_as_int_label(base[idx][1]) for idx in range(len(base))]
        rng = np.random.default_rng(seed)
        shuffled = np.asarray(labels, dtype=int).copy()
        rng.shuffle(shuffled)
        self.shuffled_labels = shuffled.astype(int).tolist()
        self.info = LabelShuffleInfo(
            seed=seed,
            n_samples=len(labels),
            original_label_counts=_counts(labels),
            shuffled_label_counts=_counts(self.shuffled_labels),
        )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        sample = self.base[index]
        shuffled_y = int(self.shuffled_labels[index])
        if isinstance(sample, tuple):
            return (sample[0], shuffled_y, *sample[2:])
        if isinstance(sample, list):
            return [sample[0], shuffled_y, *sample[2:]]
        if isinstance(sample, dict):
            out = dict(sample)
            out["y"] = shuffled_y
            return out
        raise TypeError(f"Unsupported sample type for label shuffling: {type(sample)!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run label-shuffled training controls on BNCI cross-session splits.")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1])
    parser.add_argument("--models", nargs="+", default=["eegnet", "shallowconvnet", "deep4net"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="results/controls/label_shuffle")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.jsonl"

    for subject in args.subjects:
        loaders = build_bnci_cross_session_loaders(
            subject_id=subject,
            batch_size=args.batch_size,
            seed=args.seeds[0],
        )
        for model_name in args.models:
            for seed in args.seeds:
                run_dir = output_root / f"subject_{subject:02d}" / model_name / f"seed_{seed:02d}"
                summary_file = run_dir / "summary.json"
                if args.skip_existing and summary_file.exists():
                    print(f"Skipping existing label-shuffle control: {summary_file}")
                    continue
                run_dir.mkdir(parents=True, exist_ok=True)
                record = _run_one(
                    subject=subject,
                    model_name=model_name,
                    seed=seed,
                    epochs=args.epochs,
                    device=args.device,
                    run_dir=run_dir,
                    loaders=loaders,
                )
                safe_record = json_safe(record)
                summary_file.write_text(
                    json.dumps(safe_record, allow_nan=False, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                with summary_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(safe_record, allow_nan=False, sort_keys=True) + "\n")
                print(json.dumps(_short_status(safe_record), allow_nan=False, sort_keys=True))


def _run_one(
    *,
    subject: int,
    model_name: str,
    seed: int,
    epochs: int,
    device: str,
    run_dir: Path,
    loaders,
) -> dict[str, Any]:
    set_seed(seed)
    train_dataset = LabelShuffledDataset(loaders.train_loader.dataset, seed=seed + 10_000)
    generator = torch.Generator()
    generator.manual_seed(seed)
    shuffled_train_loader = DataLoader(
        train_dataset,
        batch_size=loaders.train_loader.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    model = build_model(
        ModelConfig(
            name=model_name,
            n_channels=loaders.n_channels,
            n_outputs=loaders.n_outputs,
            n_times=loaders.n_times,
        )
    )
    records = fit_supervised(
        model,
        shuffled_train_loader,
        loaders.validation_loader,
        TrainingConfig(
            max_epochs=epochs,
            seed=seed,
            device=device,
            output_dir=str(run_dir),
            compute_neuromfa=True,
            include_inputs_in_graph=True,
        ),
    )
    test_metrics = evaluate_model(model.to(device), loaders.test_loader, device=device)
    final_validation = records[-1].validation
    return {
        "experiment": "label_shuffle_control",
        "subject": subject,
        "model": model_name,
        "seed": seed,
        "epochs": epochs,
        "metadata": loaders.metadata,
        "label_shuffle": train_dataset.info.__dict__,
        "final_shuffled_train": records[-1].train,
        "final_true_validation": final_validation,
        "true_test": test_metrics.to_dict(),
        "generalization_gap_balanced_accuracy": final_validation["balanced_accuracy"] - test_metrics.balanced_accuracy,
        "last_weight_neuromfa": records[-1].neuromfa,
        "run_dir": str(run_dir),
    }


def _short_status(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "subject": record["subject"],
        "model": record["model"],
        "seed": record["seed"],
        "epochs": record["epochs"],
        "shuffled_train_balanced_accuracy": record["final_shuffled_train"]["balanced_accuracy"],
        "true_validation_balanced_accuracy": record["final_true_validation"]["balanced_accuracy"],
        "true_test_balanced_accuracy": record["true_test"]["balanced_accuracy"],
        "run_dir": record["run_dir"],
    }


def _as_int_label(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.detach().cpu().item())
    return int(value)


def _counts(labels: list[int]) -> dict[int, int]:
    values, counts = np.unique(np.asarray(labels, dtype=int), return_counts=True)
    return {int(value): int(count) for value, count in zip(values, counts)}


if __name__ == "__main__":
    main()
