from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from neuromfabci.data.bnci import build_bnci_cross_session_loaders
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.train.evaluate import _batch_xy
from neuromfabci.utils import json_safe


DEFAULT_STRATEGIES = [
    "validation_epoch20_only",
    "mean_r2_early_slope_1_20_only",
    "validation_epoch20_plus_spectrum_width_change_1_20",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Experiment 1 selected checkpoints under EEG channel masking.")
    parser.add_argument("--experiment-root", default="results/experiment1_cross_session_full_e100")
    parser.add_argument("--selection-csv", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES)
    parser.add_argument("--mask-fractions", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    parser.add_argument("--mask-repeats", type=int, default=5)
    parser.add_argument("--checkpoint-epoch", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    selection_csv = Path(args.selection_csv) if args.selection_csv else (
        experiment_root / "dynamics" / "experiment1_dynamics_seed_selection.csv"
    )
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "controls" / "channel_masking"
    output_dir.mkdir(parents=True, exist_ok=True)

    selection = pd.read_csv(selection_csv)
    selection = selection[selection["strategy"].isin(args.strategies)].copy()
    if selection.empty:
        raise ValueError("No selected rows matched the requested strategies.")

    rows: list[dict[str, Any]] = []
    device = torch.device(args.device)
    for subject, subject_df in selection.groupby("subject"):
        loaders = build_bnci_cross_session_loaders(
            subject_id=int(subject),
            batch_size=args.batch_size,
            seed=1,
        )
        cache: dict[tuple[str, int], torch.nn.Module] = {}
        for record in subject_df.to_dict(orient="records"):
            model_name = str(record["model"])
            seed = int(record["selected_seed"])
            key = (model_name, seed)
            if key not in cache:
                cache[key] = _load_model(
                    experiment_root=experiment_root,
                    subject=int(subject),
                    model_name=model_name,
                    seed=seed,
                    checkpoint_epoch=args.checkpoint_epoch,
                    n_channels=loaders.n_channels,
                    n_outputs=loaders.n_outputs,
                    n_times=loaders.n_times,
                    device=device,
                )
            model = cache[key]
            for fraction in args.mask_fractions:
                repeats = 1 if fraction == 0 else args.mask_repeats
                for repeat in range(repeats):
                    masked_channels = _masked_channels(
                        n_channels=loaders.n_channels,
                        fraction=float(fraction),
                        subject=int(subject),
                        repeat=repeat,
                    )
                    balanced_accuracy = _evaluate_masked(
                        model,
                        loaders.test_loader,
                        masked_channels=masked_channels,
                        device=device,
                    )
                    rows.append(
                        {
                            "subject": int(subject),
                            "model": model_name,
                            "strategy": str(record["strategy"]),
                            "selected_seed": seed,
                            "checkpoint_epoch": int(args.checkpoint_epoch),
                            "mask_fraction": float(fraction),
                            "mask_repeat": int(repeat),
                            "n_masked_channels": int(len(masked_channels)),
                            "masked_channels": masked_channels,
                            "balanced_accuracy": balanced_accuracy,
                            "unmasked_selected_test_balanced_accuracy": float(record["selected_test_balanced_accuracy"]),
                        }
                    )
        print(f"Subject {int(subject)} complete")

    per_eval = pd.DataFrame(rows)
    per_eval.to_csv(output_dir / "channel_masking_per_eval.csv", index=False)
    summary = summarize_channel_masking(per_eval)
    summary.to_csv(output_dir / "channel_masking_summary.csv", index=False)
    report = {
        "experiment_root": str(experiment_root),
        "selection_csv": str(selection_csv),
        "checkpoint_epoch": int(args.checkpoint_epoch),
        "mask_fractions": [float(value) for value in args.mask_fractions],
        "mask_repeats": int(args.mask_repeats),
        "strategies": list(args.strategies),
        "n_evaluations": int(len(per_eval)),
        "n_subject_model_strategy_groups": int(
            per_eval[["subject", "model", "strategy"]].drop_duplicates().shape[0]
        ),
        "summary": summary.to_dict(orient="records"),
    }
    (output_dir / "channel_masking_report.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def summarize_channel_masking(per_eval: pd.DataFrame) -> pd.DataFrame:
    clean = (
        per_eval[per_eval["mask_fraction"] == 0]
        .groupby(["subject", "model", "strategy"], as_index=False)["balanced_accuracy"]
        .mean()
        .rename(columns={"balanced_accuracy": "clean_balanced_accuracy"})
    )
    masked = per_eval.merge(clean, on=["subject", "model", "strategy"], how="left")
    masked["drop_from_clean_balanced_accuracy"] = masked["clean_balanced_accuracy"] - masked["balanced_accuracy"]
    return (
        masked.groupby(["strategy", "mask_fraction"], as_index=False)
        .agg(
            groups=("balanced_accuracy", "count"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            sem_balanced_accuracy=("balanced_accuracy", _sem),
            mean_drop_from_clean_balanced_accuracy=("drop_from_clean_balanced_accuracy", "mean"),
            sem_drop_from_clean_balanced_accuracy=("drop_from_clean_balanced_accuracy", _sem),
        )
        .sort_values(["strategy", "mask_fraction"])
    )


def _load_model(
    *,
    experiment_root: Path,
    subject: int,
    model_name: str,
    seed: int,
    checkpoint_epoch: int,
    n_channels: int,
    n_outputs: int,
    n_times: int,
    device: torch.device,
) -> torch.nn.Module:
    checkpoint_path = (
        experiment_root
        / f"subject_{subject:02d}"
        / model_name
        / f"seed_{seed:02d}"
        / "checkpoints"
        / f"epoch_{checkpoint_epoch:03d}.pt"
    )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    model = build_model(
        ModelConfig(
            name=model_name,
            n_channels=n_channels,
            n_outputs=n_outputs,
            n_times=n_times,
        )
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def _masked_channels(*, n_channels: int, fraction: float, subject: int, repeat: int) -> list[int]:
    if fraction <= 0:
        return []
    n_masked = max(1, min(n_channels, int(round(n_channels * fraction))))
    seed = subject * 10_000 + int(round(fraction * 1_000)) * 100 + repeat
    rng = np.random.default_rng(seed)
    return sorted(int(value) for value in rng.choice(n_channels, size=n_masked, replace=False).tolist())


def _evaluate_masked(
    model: torch.nn.Module,
    dataloader,
    *,
    masked_channels: list[int],
    device: torch.device,
) -> float:
    targets: list[int] = []
    predictions: list[int] = []
    with torch.no_grad():
        for batch in dataloader:
            x, y = _batch_xy(batch)
            x = x.to(device=device, dtype=torch.float32).clone()
            if masked_channels:
                x[:, masked_channels, :] = 0.0
            logits = model(x)
            predictions.extend(logits.argmax(dim=1).detach().cpu().numpy().astype(int).tolist())
            targets.extend(y.detach().cpu().numpy().astype(int).tolist())
    return float(balanced_accuracy_score(np.asarray(targets), np.asarray(predictions)))


def _sem(values: pd.Series) -> float:
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0


if __name__ == "__main__":
    main()
