from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from neuromfabci.data.bnci import build_bnci_loso_loaders
from neuromfabci.graphs import build_activation_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.train.evaluate import evaluate_model
from neuromfabci.train.train import TrainingConfig, fit_supervised, set_seed
from neuromfabci.utils import json_safe


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 2: BNCI leave-one-subject-out generalization.")
    parser.add_argument("--held-out-subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--source-subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--models", nargs="+", default=["eegnet", "deep4net"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="results/experiment2_loso")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--activation-neuromfa", action="store_true")
    parser.add_argument("--activation-max-batches", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.jsonl"

    for held_out_subject in args.held_out_subjects:
        loaders = build_bnci_loso_loaders(
            held_out_subject=held_out_subject,
            subject_ids=args.source_subjects,
            batch_size=args.batch_size,
            seed=args.seeds[0],
        )
        for model_name in args.models:
            for seed in args.seeds:
                run_dir = output_root / f"heldout_subject_{held_out_subject:02d}" / model_name / f"seed_{seed:02d}"
                summary_file = run_dir / "summary.json"
                if args.skip_existing and summary_file.exists():
                    print(f"Skipping existing run: {summary_file}")
                    continue
                run_dir.mkdir(parents=True, exist_ok=True)
                record = _run_one(
                    held_out_subject=held_out_subject,
                    model_name=model_name,
                    seed=seed,
                    epochs=args.epochs,
                    device=args.device,
                    run_dir=run_dir,
                    loaders=loaders,
                    activation_neuromfa=args.activation_neuromfa,
                    activation_max_batches=args.activation_max_batches,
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
    held_out_subject: int,
    model_name: str,
    seed: int,
    epochs: int,
    device: str,
    run_dir: Path,
    loaders,
    activation_neuromfa: bool,
    activation_max_batches: int,
) -> dict[str, Any]:
    set_seed(seed)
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
        loaders.train_loader,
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
    activation_payload = None
    if activation_neuromfa:
        activation_graph = build_activation_nin(
            model,
            loaders.validation_loader,
            max_batches=activation_max_batches,
            device=device,
        )
        activation_payload = compute_neuromfa_metrics(activation_graph, symmetrize=True).to_dict()

    final_validation = records[-1].validation
    return {
        "experiment": "experiment2_loso",
        "held_out_subject": held_out_subject,
        "model": model_name,
        "seed": seed,
        "epochs": epochs,
        "metadata": loaders.metadata,
        "final_validation": final_validation,
        "test": test_metrics.to_dict(),
        "generalization_gap_balanced_accuracy": final_validation["balanced_accuracy"] - test_metrics.balanced_accuracy,
        "last_weight_neuromfa": records[-1].neuromfa,
        "activation_neuromfa": activation_payload,
        "run_dir": str(run_dir),
    }


def _short_status(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "held_out_subject": record["held_out_subject"],
        "model": record["model"],
        "seed": record["seed"],
        "epochs": record["epochs"],
        "validation_balanced_accuracy": record["final_validation"]["balanced_accuracy"],
        "target_test_balanced_accuracy": record["test"]["balanced_accuracy"],
        "generalization_gap_balanced_accuracy": record["generalization_gap_balanced_accuracy"],
        "run_dir": record["run_dir"],
    }


if __name__ == "__main__":
    main()
