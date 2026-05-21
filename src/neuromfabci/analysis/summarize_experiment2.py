from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from neuromfabci.utils import json_safe


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Experiment 2 LOSO results.")
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for record in _load_records(experiment_root / "summary.jsonl"):
        neuromfa = record.get("last_weight_neuromfa") or {}
        rows.append(
            {
                "held_out_subject": record["held_out_subject"],
                "model": record["model"],
                "seed": record["seed"],
                "epochs": record["epochs"],
                "validation_balanced_accuracy": record["final_validation"]["balanced_accuracy"],
                "validation_loss": record["final_validation"]["loss"],
                "target_test_balanced_accuracy": record["test"]["balanced_accuracy"],
                "target_test_macro_f1": record["test"]["macro_f1"],
                "target_test_cohen_kappa": record["test"]["cohen_kappa"],
                "generalization_gap_balanced_accuracy": record["generalization_gap_balanced_accuracy"],
                "weight_spectrum_width": neuromfa.get("spectrum_width"),
                "weight_alpha_peak": neuromfa.get("alpha_peak"),
                "weight_mean_r2": neuromfa.get("mean_r2"),
                "weight_n_nodes": neuromfa.get("n_nodes"),
                "weight_n_edges": neuromfa.get("n_edges"),
                "n_train": record["metadata"]["n_train"],
                "n_validation": record["metadata"]["n_validation"],
                "n_test": record["metadata"]["n_test"],
                "run_dir": record["run_dir"],
            }
        )

    per_run = pd.DataFrame(rows)
    per_run.to_csv(output_dir / "experiment2_loso_per_run.csv", index=False)
    by_model = (
        per_run.groupby("model", as_index=False)
        .agg(
            runs=("target_test_balanced_accuracy", "count"),
            mean_target_test_balanced_accuracy=("target_test_balanced_accuracy", "mean"),
            std_target_test_balanced_accuracy=("target_test_balanced_accuracy", "std"),
            mean_validation_balanced_accuracy=("validation_balanced_accuracy", "mean"),
            mean_generalization_gap=("generalization_gap_balanced_accuracy", "mean"),
            mean_weight_spectrum_width=("weight_spectrum_width", "mean"),
            mean_weight_alpha_peak=("weight_alpha_peak", "mean"),
            mean_weight_r2=("weight_mean_r2", "mean"),
        )
        .sort_values("mean_target_test_balanced_accuracy", ascending=False)
    )
    by_model.to_csv(output_dir / "experiment2_loso_by_model.csv", index=False)

    report = {
        "n_runs": int(len(per_run)),
        "held_out_subjects": sorted(int(value) for value in per_run["held_out_subject"].unique().tolist()),
        "models": sorted(str(value) for value in per_run["model"].unique().tolist()),
        "seeds": sorted(int(value) for value in per_run["seed"].unique().tolist()),
        "by_model": by_model.to_dict(orient="records"),
    }
    (output_dir / "experiment2_loso_summary.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def _load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    main()
