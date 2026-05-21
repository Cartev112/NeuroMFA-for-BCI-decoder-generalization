from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Experiment 1 cross-session runs.")
    parser.add_argument("summary_jsonl")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    summary_path = Path(args.summary_jsonl)
    output_dir = Path(args.output_dir) if args.output_dir else summary_path.parent / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in summary_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [_flatten_record(record) for record in records]
    df = pd.DataFrame(rows)
    per_run_path = output_dir / "experiment1_per_run.csv"
    model_summary_path = output_dir / "experiment1_by_model.csv"
    subject_model_summary_path = output_dir / "experiment1_by_subject_model.csv"

    df.to_csv(per_run_path, index=False)
    by_model = (
        df.groupby("model", as_index=False)
        .agg(
            runs=("test_balanced_accuracy", "count"),
            mean_test_balanced_accuracy=("test_balanced_accuracy", "mean"),
            std_test_balanced_accuracy=("test_balanced_accuracy", "std"),
            mean_validation_balanced_accuracy=("validation_balanced_accuracy", "mean"),
            mean_generalization_gap=("generalization_gap_balanced_accuracy", "mean"),
            mean_test_macro_f1=("test_macro_f1", "mean"),
            mean_weight_spectrum_width=("weight_spectrum_width", "mean"),
            mean_weight_alpha_peak=("weight_alpha_peak", "mean"),
            mean_weight_r2=("weight_mean_r2", "mean"),
        )
        .sort_values("mean_test_balanced_accuracy", ascending=False)
    )
    by_model.to_csv(model_summary_path, index=False)

    by_subject_model = (
        df.groupby(["subject", "model"], as_index=False)
        .agg(
            runs=("test_balanced_accuracy", "count"),
            mean_test_balanced_accuracy=("test_balanced_accuracy", "mean"),
            std_test_balanced_accuracy=("test_balanced_accuracy", "std"),
            mean_validation_balanced_accuracy=("validation_balanced_accuracy", "mean"),
            mean_generalization_gap=("generalization_gap_balanced_accuracy", "mean"),
            mean_weight_spectrum_width=("weight_spectrum_width", "mean"),
            mean_weight_alpha_peak=("weight_alpha_peak", "mean"),
        )
        .sort_values(["subject", "mean_test_balanced_accuracy"], ascending=[True, False])
    )
    by_subject_model.to_csv(subject_model_summary_path, index=False)

    print(by_model.to_string(index=False))
    print(f"\nWrote {per_run_path}")
    print(f"Wrote {model_summary_path}")
    print(f"Wrote {subject_model_summary_path}")


def _flatten_record(record: dict) -> dict:
    weight = record.get("last_weight_neuromfa") or {}
    test = record["test"]
    validation = record["final_validation"]
    return {
        "subject": record["subject"],
        "model": record["model"],
        "seed": record["seed"],
        "epochs": record["epochs"],
        "validation_balanced_accuracy": validation["balanced_accuracy"],
        "validation_accuracy": validation["accuracy"],
        "test_balanced_accuracy": test["balanced_accuracy"],
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "test_cohen_kappa": test["cohen_kappa"],
        "generalization_gap_balanced_accuracy": record["generalization_gap_balanced_accuracy"],
        "weight_spectrum_width": weight.get("spectrum_width"),
        "weight_alpha_peak": weight.get("alpha_peak"),
        "weight_asymmetry": weight.get("asymmetry"),
        "weight_mean_r2": weight.get("mean_r2"),
        "weight_n_nodes": weight.get("n_nodes"),
        "weight_n_edges": weight.get("n_edges"),
        "run_dir": record["run_dir"],
    }


if __name__ == "__main__":
    main()
