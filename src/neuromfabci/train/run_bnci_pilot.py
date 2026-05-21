from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from neuromfabci.data.bnci import build_bnci_cross_session_loaders
from neuromfabci.graphs import build_activation_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.train.evaluate import evaluate_model
from neuromfabci.train.train import TrainingConfig, fit_supervised, set_seed
from neuromfabci.utils import json_safe


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a small BNCI2014_001 cross-session pilot.")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--model", default="deep4net", choices=["tiny", "eegnet", "shallowconvnet", "deep4net"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="results/bnci_pilot")
    parser.add_argument("--activation-neuromfa", action="store_true")
    parser.add_argument("--activation-max-batches", type=int, default=4)
    args = parser.parse_args()

    loaders = build_bnci_cross_session_loaders(
        subject_id=args.subject,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    set_seed(args.seed)
    model = build_model(
        ModelConfig(
            name=args.model,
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
            max_epochs=args.epochs,
            seed=args.seed,
            device=args.device,
            output_dir=args.output_dir,
            compute_neuromfa=True,
            include_inputs_in_graph=True,
        ),
    )
    test_metrics = evaluate_model(model.to(args.device), loaders.test_loader, device=args.device)
    activation_payload = None
    if args.activation_neuromfa:
        activation_graph = build_activation_nin(
            model,
            loaders.validation_loader,
            max_batches=args.activation_max_batches,
            device=args.device,
        )
        activation_payload = compute_neuromfa_metrics(activation_graph, symmetrize=True).to_dict()

    payload = {
        "metadata": loaders.metadata,
        "final_epoch": records[-1].epoch,
        "final_validation": records[-1].validation,
        "test": test_metrics.to_dict(),
        "last_weight_neuromfa": records[-1].neuromfa,
        "activation_neuromfa": activation_payload,
    }
    output_path = Path(args.output_dir) / "pilot_summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = json_safe(payload)
    output_path.write_text(json.dumps(safe_payload, allow_nan=False, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(safe_payload, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
