from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from neuromfabci.utils import json_safe


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize label-shuffled training control runs.")
    parser.add_argument("control_root")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--real-experiment-root", default="results/experiment1_cross_session_full_e100")
    args = parser.parse_args()

    control_root = Path(args.control_root)
    output_dir = Path(args.output_dir) if args.output_dir else control_root / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    control = load_control(control_root / "summary.jsonl")
    real = load_real_epoch_metrics(Path(args.real_experiment_root), epoch=int(control["epochs"].max()))
    merged = control.merge(real, on=["subject", "model", "seed"], how="left")
    merged.to_csv(output_dir / "label_shuffle_per_run.csv", index=False)

    by_model = (
        merged.groupby("model", as_index=False)
        .agg(
            runs=("true_test_balanced_accuracy", "count"),
            mean_control_shuffled_train_ba=("shuffled_train_balanced_accuracy", "mean"),
            mean_control_true_validation_ba=("true_validation_balanced_accuracy", "mean"),
            mean_control_true_test_ba=("true_test_balanced_accuracy", "mean"),
            mean_real_epoch_validation_ba=("real_epoch_validation_balanced_accuracy", "mean"),
            mean_control_spectrum_width=("control_spectrum_width", "mean"),
            mean_real_epoch_spectrum_width=("real_epoch_spectrum_width", "mean"),
            mean_control_alpha_peak=("control_alpha_peak", "mean"),
            mean_real_epoch_alpha_peak=("real_epoch_alpha_peak", "mean"),
            mean_control_mean_r2=("control_mean_r2", "mean"),
            mean_real_epoch_mean_r2=("real_epoch_mean_r2", "mean"),
        )
        .sort_values("model")
    )
    by_model.to_csv(output_dir / "label_shuffle_by_model.csv", index=False)

    report = {
        "n_runs": int(len(merged)),
        "subjects": sorted(int(value) for value in merged["subject"].unique().tolist()),
        "models": sorted(str(value) for value in merged["model"].unique().tolist()),
        "seeds": sorted(int(value) for value in merged["seed"].unique().tolist()),
        "epochs": sorted(int(value) for value in merged["epochs"].unique().tolist()),
        "by_model": by_model.to_dict(orient="records"),
    }
    (output_dir / "label_shuffle_summary.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def load_control(path: Path) -> pd.DataFrame:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
        weight = record.get("last_weight_neuromfa") or {}
        rows.append(
            {
                "subject": int(record["subject"]),
                "model": record["model"],
                "seed": int(record["seed"]),
                "epochs": int(record["epochs"]),
                "shuffled_train_balanced_accuracy": record["final_shuffled_train"]["balanced_accuracy"],
                "true_validation_balanced_accuracy": record["final_true_validation"]["balanced_accuracy"],
                "true_test_balanced_accuracy": record["true_test"]["balanced_accuracy"],
                "control_spectrum_width": weight.get("spectrum_width"),
                "control_alpha_peak": weight.get("alpha_peak"),
                "control_mean_r2": weight.get("mean_r2"),
                "run_dir": record["run_dir"],
            }
        )
    return pd.DataFrame(rows)


def load_real_epoch_metrics(experiment_root: Path, *, epoch: int) -> pd.DataFrame:
    summary_path = experiment_root / "summary.jsonl"
    records = [json.loads(line) for line in summary_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
        metrics_path = Path(record["run_dir"]) / "metrics.jsonl"
        checkpoints = [
            json.loads(line)
            for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        selected = next((row for row in checkpoints if int(row["epoch"]) == epoch), None)
        if selected is None:
            continue
        neuromfa = selected.get("neuromfa") or {}
        validation = selected.get("validation") or {}
        rows.append(
            {
                "subject": int(record["subject"]),
                "model": record["model"],
                "seed": int(record["seed"]),
                "real_epoch": epoch,
                "real_epoch_validation_balanced_accuracy": validation.get("balanced_accuracy"),
                "real_epoch_spectrum_width": neuromfa.get("spectrum_width"),
                "real_epoch_alpha_peak": neuromfa.get("alpha_peak"),
                "real_epoch_mean_r2": neuromfa.get("mean_r2"),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
