from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from neuromfabci.utils import json_safe


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Experiment 3 limited-calibration results.")
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for record in _load_records(experiment_root / "summary.jsonl"):
        source_neuromfa = record.get("source_weight_neuromfa") or {}
        final_neuromfa = record.get("final_weight_neuromfa") or {}
        rows.append(
            {
                "held_out_subject": record["held_out_subject"],
                "model": record["model"],
                "seed": record["seed"],
                "calibration_fraction": record["calibration_fraction"],
                "n_calibration": record["metadata"]["n_calibration"],
                "pretrain_epochs": record["pretrain_epochs"],
                "adaptation_epochs": record["adaptation_epochs"],
                "source_validation_balanced_accuracy": record["source_validation"]["balanced_accuracy"],
                "zero_shot_target_balanced_accuracy": record["zero_shot_target_test"]["balanced_accuracy"],
                "target_test_balanced_accuracy": record["target_test"]["balanced_accuracy"],
                "target_test_gain_over_zero_shot": record["target_test_gain_over_zero_shot"],
                "target_test_macro_f1": record["target_test"]["macro_f1"],
                "source_spectrum_width": source_neuromfa.get("spectrum_width"),
                "source_alpha_peak": source_neuromfa.get("alpha_peak"),
                "source_mean_r2": source_neuromfa.get("mean_r2"),
                "final_spectrum_width": final_neuromfa.get("spectrum_width"),
                "final_alpha_peak": final_neuromfa.get("alpha_peak"),
                "final_mean_r2": final_neuromfa.get("mean_r2"),
                "run_dir": record["run_dir"],
            }
        )

    per_run = pd.DataFrame(rows)
    per_run.to_csv(output_dir / "experiment3_calibration_per_run.csv", index=False)
    by_fraction = (
        per_run.groupby(["model", "calibration_fraction"], as_index=False)
        .agg(
            runs=("target_test_balanced_accuracy", "count"),
            mean_n_calibration=("n_calibration", "mean"),
            mean_target_test_balanced_accuracy=("target_test_balanced_accuracy", "mean"),
            std_target_test_balanced_accuracy=("target_test_balanced_accuracy", "std"),
            mean_gain_over_zero_shot=("target_test_gain_over_zero_shot", "mean"),
            mean_source_spectrum_width=("source_spectrum_width", "mean"),
            mean_final_spectrum_width=("final_spectrum_width", "mean"),
        )
        .sort_values(["model", "calibration_fraction"])
    )
    by_fraction.to_csv(output_dir / "experiment3_calibration_by_fraction.csv", index=False)

    report = {
        "n_runs": int(len(per_run)),
        "held_out_subjects": sorted(int(value) for value in per_run["held_out_subject"].unique().tolist()),
        "models": sorted(str(value) for value in per_run["model"].unique().tolist()),
        "seeds": sorted(int(value) for value in per_run["seed"].unique().tolist()),
        "calibration_fractions": sorted(float(value) for value in per_run["calibration_fraction"].unique().tolist()),
        "by_fraction": by_fraction.to_dict(orient="records"),
    }
    (output_dir / "experiment3_calibration_summary.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def _load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


if __name__ == "__main__":
    main()
