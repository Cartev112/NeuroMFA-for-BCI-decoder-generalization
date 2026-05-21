from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from neuromfabci.utils import json_safe


METRICS = ["spectrum_width", "alpha_peak", "mean_r2"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize trained-minus-control NeuroMFA evidence across controls.")
    parser.add_argument("--experiment-root", default="results/experiment1_cross_session_full_e100")
    parser.add_argument("--label-shuffle-root", default="results/controls/label_shuffle_seed1_e20")
    parser.add_argument("--output-dir", default="results/control_synthesis")
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    label_shuffle_root = Path(args.label_shuffle_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random_by_model = pd.read_csv(experiment_root / "controls" / "random_initialization" / "experiment1_random_initialization_by_model.csv")
    shuffled_by_model = pd.read_csv(experiment_root / "controls" / "shuffled_weights" / "experiment1_shuffled_weight_by_model.csv")
    label_by_model = pd.read_csv(label_shuffle_root / "tables" / "label_shuffle_by_model.csv")

    synthesis = build_synthesis(random_by_model, shuffled_by_model, label_by_model)
    synthesis.to_csv(output_dir / "trained_minus_control_synthesis_by_model.csv", index=False)

    metric_summary = summarize_by_control(synthesis)
    metric_summary.to_csv(output_dir / "trained_minus_control_synthesis_summary.csv", index=False)

    markdown = render_markdown(synthesis, metric_summary)
    (output_dir / "trained_minus_control_synthesis.md").write_text(markdown, encoding="utf-8")

    report = {
        "experiment_root": str(experiment_root),
        "label_shuffle_root": str(label_shuffle_root),
        "n_rows": int(len(synthesis)),
        "models": sorted(synthesis["model"].unique().tolist()),
        "control_types": sorted(synthesis["control_type"].unique().tolist()),
        "interpretation": {
            "random_initialization": "Tests whether trained final spectra differ from architecture priors.",
            "shuffled_weights": "Tests whether trained final spectra depend on within-layer learned arrangement beyond weight-value marginals.",
            "label_shuffle": "Tests whether real labels produce different epoch-20 spectra than meaningless supervised optimization.",
        },
    }
    (output_dir / "trained_minus_control_synthesis_report.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def build_synthesis(
    random_by_model: pd.DataFrame,
    shuffled_by_model: pd.DataFrame,
    label_by_model: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for _, row in random_by_model.iterrows():
        model = row["model"]
        for metric in METRICS:
            rows.append(
                {
                    "control_type": "random_initialization",
                    "comparison": "trained_epoch100_minus_random_init",
                    "model": model,
                    "metric": metric,
                    "trained_value": row[f"mean_trained_{metric}"],
                    "control_value": row[f"mean_random_{metric}"],
                    "trained_minus_control": row[f"mean_{metric}_trained_minus_random"],
                    "runs": int(row["runs"]),
                    "control_interpretation": "Movement away from architecture prior.",
                }
            )
    for _, row in shuffled_by_model.iterrows():
        model = row["model"]
        for metric in METRICS:
            rows.append(
                {
                    "control_type": "shuffled_weights",
                    "comparison": "trained_epoch100_minus_layer_shuffled",
                    "model": model,
                    "metric": metric,
                    "trained_value": row[f"mean_real_{metric}"],
                    "control_value": row[f"mean_shuffled_{metric}"],
                    "trained_minus_control": row[f"mean_{metric}_real_minus_shuffled"],
                    "runs": int(row["runs"]),
                    "control_interpretation": "Organization beyond layer-wise weight distribution.",
                }
            )
    for _, row in label_by_model.iterrows():
        model = row["model"]
        for metric in METRICS:
            rows.append(
                {
                    "control_type": "label_shuffle",
                    "comparison": "real_label_epoch20_minus_label_shuffled_epoch20",
                    "model": model,
                    "metric": metric,
                    "trained_value": row[f"mean_real_epoch_{metric}"],
                    "control_value": row[f"mean_control_{metric}"],
                    "trained_minus_control": row[f"mean_real_epoch_{metric}"] - row[f"mean_control_{metric}"],
                    "runs": int(row["runs"]),
                    "control_interpretation": "Task-label specificity at matched epoch count.",
                }
            )
    result = pd.DataFrame(rows)
    return result.sort_values(["control_type", "model", "metric"])


def summarize_by_control(synthesis: pd.DataFrame) -> pd.DataFrame:
    return (
        synthesis.groupby(["control_type", "metric"], as_index=False)
        .agg(
            mean_trained_minus_control=("trained_minus_control", "mean"),
            max_abs_trained_minus_control=("trained_minus_control", lambda value: float(value.abs().max())),
            models_positive=("trained_minus_control", lambda value: int((value > 0).sum())),
            models_negative=("trained_minus_control", lambda value: int((value < 0).sum())),
        )
        .sort_values(["control_type", "metric"])
    )


def render_markdown(synthesis: pd.DataFrame, metric_summary: pd.DataFrame) -> str:
    lines = [
        "# Trained-Minus-Control NeuroMFA Synthesis",
        "",
        "This table summarizes which NeuroMFA differences survive when trained models are compared against the key controls.",
        "",
        "Interpretation: raw final spectra are architecture-sensitive; trained-minus-control quantities are more conceptually defensible because they ask how far training moved a model away from a prior or failure condition.",
        "",
        "## By Model",
        "",
        synthesis.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## By Control Type",
        "",
        metric_summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Report Framing",
        "",
        "- Random initialization asks whether trained spectra differ from architecture priors.",
        "- Shuffled weights ask whether learned organization matters beyond layer-wise weight-value distributions.",
        "- Label shuffling asks whether real task labels create different structure than meaningless supervised optimization.",
        "- The current evidence supports NeuroMFA as a structural diagnostic, not as a standalone final-performance predictor.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
