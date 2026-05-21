from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch

from neuromfabci.data.bnci import build_bnci_calibration_data, build_target_calibration_loaders
from neuromfabci.graphs import build_weight_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.train.evaluate import evaluate_model
from neuromfabci.train.train import TrainingConfig, fit_supervised, set_seed
from neuromfabci.utils import json_safe


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 3: limited target-subject calibration.")
    parser.add_argument("--held-out-subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--source-subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--models", nargs="+", default=["eegnet", "deep4net"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--calibration-fractions", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.25, 0.50, 1.0])
    parser.add_argument("--pretrain-epochs", type=int, default=20)
    parser.add_argument("--adaptation-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-dir", default="results/experiment3_calibration")
    parser.add_argument("--pretrain-cache-root", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "summary.jsonl"

    for held_out_subject in args.held_out_subjects:
        data = build_bnci_calibration_data(
            held_out_subject=held_out_subject,
            subject_ids=args.source_subjects,
            batch_size=args.batch_size,
            seed=args.seeds[0],
        )
        for model_name in args.models:
            for seed in args.seeds:
                base_dir = output_root / f"heldout_subject_{held_out_subject:02d}" / model_name / f"seed_{seed:02d}"
                pretrain_payload, source_state = _load_or_run_pretrain(
                    data=data,
                    model_name=model_name,
                    seed=seed,
                    epochs=args.pretrain_epochs,
                    device=args.device,
                    base_dir=base_dir,
                    pretrain_cache_root=Path(args.pretrain_cache_root) if args.pretrain_cache_root else None,
                    skip_existing=args.skip_existing,
                )
                for fraction in args.calibration_fractions:
                    run_dir = base_dir / _fraction_label(fraction)
                    summary_file = run_dir / "summary.json"
                    if args.skip_existing and summary_file.exists():
                        print(f"Skipping existing calibration run: {summary_file}")
                        continue
                    record = _run_calibration_fraction(
                        data=data,
                        model_name=model_name,
                        seed=seed,
                        fraction=fraction,
                        pretrain_epochs=args.pretrain_epochs,
                        adaptation_epochs=args.adaptation_epochs,
                        device=args.device,
                        run_dir=run_dir,
                        source_state=source_state,
                        pretrain_payload=pretrain_payload,
                    )
                    safe_record = json_safe(record)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    summary_file.write_text(
                        json.dumps(safe_record, allow_nan=False, indent=2, sort_keys=True),
                        encoding="utf-8",
                    )
                    with summary_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(safe_record, allow_nan=False, sort_keys=True) + "\n")
                    print(json.dumps(_short_status(safe_record), allow_nan=False, sort_keys=True))


def _load_or_run_pretrain(
    *,
    data,
    model_name: str,
    seed: int,
    epochs: int,
    device: str,
    base_dir: Path,
    pretrain_cache_root: Path | None,
    skip_existing: bool,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    pretrain_dir = base_dir / "pretrain_source"
    summary_file = pretrain_dir / "summary.json"
    checkpoint_path = pretrain_dir / "checkpoints" / f"epoch_{epochs:03d}.pt"
    if skip_existing and summary_file.exists() and checkpoint_path.exists():
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        return payload, copy.deepcopy(checkpoint["model_state_dict"])

    if pretrain_cache_root is not None:
        cached_checkpoint = (
            pretrain_cache_root
            / f"heldout_subject_{int(data.metadata['held_out_subject']):02d}"
            / model_name
            / f"seed_{seed:02d}"
            / "checkpoints"
            / f"epoch_{epochs:03d}.pt"
        )
        if cached_checkpoint.exists():
            payload, source_state = _load_cached_pretrain(
                data=data,
                model_name=model_name,
                seed=seed,
                epochs=epochs,
                device=device,
                checkpoint_path=cached_checkpoint,
                pretrain_dir=pretrain_dir,
            )
            pretrain_dir.mkdir(parents=True, exist_ok=True)
            summary_file.write_text(
                json.dumps(json_safe(payload), allow_nan=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
            return payload, source_state

    set_seed(seed)
    model = build_model(
        ModelConfig(
            name=model_name,
            n_channels=data.n_channels,
            n_outputs=data.n_outputs,
            n_times=data.n_times,
        )
    )
    records = fit_supervised(
        model,
        data.source_train_loader,
        data.source_validation_loader,
        TrainingConfig(
            max_epochs=epochs,
            seed=seed,
            device=device,
            output_dir=str(pretrain_dir),
            compute_neuromfa=True,
            include_inputs_in_graph=True,
        ),
    )
    source_test = evaluate_model(model.to(device), data.target_test_loader, device=device)
    payload = {
        "held_out_subject": data.metadata["held_out_subject"],
        "model": model_name,
        "seed": seed,
        "pretrain_epochs": epochs,
        "metadata": data.metadata,
        "source_validation": records[-1].validation,
        "zero_shot_target_test": source_test.to_dict(),
        "source_weight_neuromfa": records[-1].neuromfa,
        "pretrain_dir": str(pretrain_dir),
    }
    safe_payload = json_safe(payload)
    pretrain_dir.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(safe_payload, allow_nan=False, indent=2, sort_keys=True), encoding="utf-8")
    return safe_payload, copy.deepcopy(model.cpu().state_dict())


def _load_cached_pretrain(
    *,
    data,
    model_name: str,
    seed: int,
    epochs: int,
    device: str,
    checkpoint_path: Path,
    pretrain_dir: Path,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    model = build_model(
        ModelConfig(
            name=model_name,
            n_channels=data.n_channels,
            n_outputs=data.n_outputs,
            n_times=data.n_times,
        )
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    source_test = evaluate_model(model.to(device), data.target_test_loader, device=device)
    graph = build_weight_nin(model.cpu(), include_inputs=True)
    source_weight_neuromfa = compute_neuromfa_metrics(graph, symmetrize=True).to_dict()
    payload = {
        "held_out_subject": data.metadata["held_out_subject"],
        "model": model_name,
        "seed": seed,
        "pretrain_epochs": epochs,
        "metadata": data.metadata,
        "source_validation": checkpoint["validation"],
        "zero_shot_target_test": source_test.to_dict(),
        "source_weight_neuromfa": source_weight_neuromfa,
        "pretrain_dir": str(pretrain_dir),
        "cached_checkpoint_path": str(checkpoint_path),
    }
    return json_safe(payload), copy.deepcopy(model.cpu().state_dict())


def _run_calibration_fraction(
    *,
    data,
    model_name: str,
    seed: int,
    fraction: float,
    pretrain_epochs: int,
    adaptation_epochs: int,
    device: str,
    run_dir: Path,
    source_state: dict[str, torch.Tensor],
    pretrain_payload: dict[str, Any],
) -> dict[str, Any]:
    model = build_model(
        ModelConfig(
            name=model_name,
            n_channels=data.n_channels,
            n_outputs=data.n_outputs,
            n_times=data.n_times,
        )
    )
    model.load_state_dict(source_state)
    calibration_loader, adaptation_validation_loader, calibration_metadata = build_target_calibration_loaders(
        data,
        calibration_fraction=fraction,
        seed=seed,
    )

    adaptation_records = []
    if calibration_loader is not None:
        adaptation_records = fit_supervised(
            model,
            calibration_loader,
            adaptation_validation_loader,
            TrainingConfig(
                max_epochs=adaptation_epochs,
                learning_rate=5e-4,
                seed=seed,
                device=device,
                output_dir=str(run_dir),
                compute_neuromfa=True,
                include_inputs_in_graph=True,
            ),
        )
        final_validation = adaptation_records[-1].validation
        final_weight_neuromfa = adaptation_records[-1].neuromfa
        completed_adaptation_epochs = adaptation_epochs
    else:
        model.to(device)
        final_validation = pretrain_payload["source_validation"]
        final_weight_neuromfa = pretrain_payload["source_weight_neuromfa"]
        completed_adaptation_epochs = 0

    target_test = evaluate_model(model.to(device), data.target_test_loader, device=device)
    if final_weight_neuromfa is None:
        graph = build_weight_nin(model.cpu(), include_inputs=True)
        final_weight_neuromfa = compute_neuromfa_metrics(graph, symmetrize=True).to_dict()

    return {
        "experiment": "experiment3_limited_calibration",
        "held_out_subject": data.metadata["held_out_subject"],
        "model": model_name,
        "seed": seed,
        "calibration_fraction": fraction,
        "pretrain_epochs": pretrain_epochs,
        "adaptation_epochs": completed_adaptation_epochs,
        "metadata": data.metadata | calibration_metadata,
        "source_validation": pretrain_payload["source_validation"],
        "zero_shot_target_test": pretrain_payload["zero_shot_target_test"],
        "final_validation": final_validation,
        "target_test": target_test.to_dict(),
        "target_test_gain_over_zero_shot": target_test.balanced_accuracy
        - pretrain_payload["zero_shot_target_test"]["balanced_accuracy"],
        "source_weight_neuromfa": pretrain_payload["source_weight_neuromfa"],
        "final_weight_neuromfa": final_weight_neuromfa,
        "run_dir": str(run_dir),
    }


def _fraction_label(fraction: float) -> str:
    return f"calib_{int(round(fraction * 1000)):03d}"


def _short_status(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "held_out_subject": record["held_out_subject"],
        "model": record["model"],
        "seed": record["seed"],
        "calibration_fraction": record["calibration_fraction"],
        "n_calibration": record["metadata"]["n_calibration"],
        "target_test_balanced_accuracy": record["target_test"]["balanced_accuracy"],
        "gain_over_zero_shot": record["target_test_gain_over_zero_shot"],
        "run_dir": record["run_dir"],
    }


if __name__ == "__main__":
    main()
