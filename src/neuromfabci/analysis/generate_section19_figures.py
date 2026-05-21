from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_COLORS = {
    "csp_lda": "#777777",
    "eegnet": "#2a6fbb",
    "shallowconvnet": "#d97904",
    "deep4net": "#2f8f5b",
}

MODEL_LABELS = {
    "csp_lda": "CSP+LDA",
    "eegnet": "EEGNet",
    "shallowconvnet": "ShallowConvNet",
    "deep4net": "Deep4Net",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the exact five main figures requested in Section 19.")
    parser.add_argument("--output-dir", default="results/section19_figures")
    parser.add_argument("--format", choices=["png", "pdf"], default="png")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt

    _set_style(plt)
    outputs = [
        plot_project_schematic(plt, output_dir, args.format),
        plot_baseline_performance(plt, output_dir, args.format),
        plot_neuromfa_spectra_over_training(plt, output_dir, args.format),
        plot_structural_metrics_vs_performance(plt, output_dir, args.format),
        plot_model_selection_improvement(plt, output_dir, args.format),
    ]
    manifest = {
        "section": "implementationplan.md Section 19",
        "format": args.format,
        "output_dir": str(output_dir),
        "figures": [str(path) for path in outputs],
    }
    (output_dir / "section19_figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


def plot_project_schematic(plt, output_dir: Path, fmt: str) -> Path:
    fig, ax = plt.subplots(figsize=(12.2, 3.2))
    ax.axis("off")
    steps = [
        ("EEG trials", "BNCI2014_001\nmotor imagery"),
        ("Decoder training", "EEGNet, ShallowConvNet,\nDeep4Net"),
        ("Checkpoints", "Epoch-level model\nsnapshots"),
        ("NIN graphs", "Weight and activation\ninteraction networks"),
        ("NeuroMFA spectra", "f(alpha), width,\nalpha peak, R2"),
        ("Prediction tests", "Generalization,\ncalibration, controls"),
    ]
    xs = np.linspace(0.08, 0.92, len(steps))
    for idx, ((title, subtitle), x) in enumerate(zip(steps, xs)):
        box = plt.Rectangle((x - 0.07, 0.36), 0.14, 0.34, transform=ax.transAxes, fill=True, color="#f7f7f7", ec="#333333")
        ax.add_patch(box)
        ax.text(x, 0.59, title, transform=ax.transAxes, ha="center", va="center", fontsize=10, fontweight="bold")
        ax.text(x, 0.45, subtitle, transform=ax.transAxes, ha="center", va="center", fontsize=8, color="#444444")
        if idx < len(steps) - 1:
            ax.annotate(
                "",
                xy=(xs[idx + 1] - 0.085, 0.53),
                xytext=(x + 0.085, 0.53),
                xycoords=ax.transAxes,
                arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#333333"},
            )
    ax.set_title("Figure 1. NeuroMFA-for-BCI Generalization Pipeline", fontsize=14, pad=12)
    return _save(fig, output_dir / f"figure1_project_schematic.{fmt}")


def plot_baseline_performance(plt, output_dir: Path, fmt: str) -> Path:
    exp1 = pd.read_csv("results/experiment1_cross_session_full_e100/tables/experiment1_per_run.csv")
    exp2 = pd.read_csv("results/experiment2_loso_5seed_e20/tables/experiment2_loso_per_run.csv")
    csp = _load_csp_baseline()

    within = (
        exp1.groupby(["subject", "model"], as_index=False)
        .agg(mean_ba=("test_balanced_accuracy", "mean"), sem_ba=("test_balanced_accuracy", _sem))
        .rename(columns={"subject": "held_out_subject"})
    )
    within = pd.concat([within, csp], ignore_index=True)
    loso = (
        exp2.groupby(["held_out_subject", "model"], as_index=False)
        .agg(mean_ba=("target_test_balanced_accuracy", "mean"), sem_ba=("target_test_balanced_accuracy", _sem))
    )

    fig, axes = plt.subplots(2, 1, figsize=(12.0, 8.0), sharex=True)
    _grouped_subject_bars(axes[0], within, include_csp=True)
    axes[0].set_title("Within-Subject Cross-Session")
    _grouped_subject_bars(axes[1], loso, include_csp=False)
    axes[1].set_title("Leave-One-Subject-Out Transfer")
    axes[1].set_xlabel("Subject")
    fig.suptitle("Figure 2. Baseline Performance Across Subjects", fontsize=14)
    return _save(fig, output_dir / f"figure2_baseline_performance.{fmt}")


def plot_neuromfa_spectra_over_training(plt, output_dir: Path, fmt: str) -> Path:
    runs = [
        {
            "label": "Good generalizer\nSubject 3, ShallowConvNet, seed 4\nTest BA=0.837",
            "path": Path("results/experiment1_cross_session_full_e100/subject_03/shallowconvnet/seed_04/metrics.jsonl"),
        },
        {
            "label": "Poor generalizer\nSubject 5, Deep4Net, seed 3\nTest BA=0.212",
            "path": Path("results/experiment1_cross_session_full_e100/subject_05/deep4net/seed_03/metrics.jsonl"),
        },
    ]
    epochs = [1, 20, 100]
    colors = {1: "#777777", 20: "#2a6fbb", 100: "#d97904"}
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6))
    for row_idx, run in enumerate(runs):
        records = _load_epoch_records(run["path"])
        spectra_ax = axes[row_idx, 0]
        metric_ax = axes[row_idx, 1]
        for epoch in epochs:
            neuromfa = records[epoch]["neuromfa"]
            alpha = np.asarray(neuromfa["alpha"], dtype=float)
            f_alpha = np.asarray(neuromfa["f_alpha"], dtype=float)
            order = np.argsort(alpha)
            spectra_ax.plot(alpha[order], f_alpha[order], marker="o", color=colors[epoch], label=f"Epoch {epoch}")
        spectra_ax.set_title(run["label"], fontsize=10)
        spectra_ax.set_xlabel("alpha")
        spectra_ax.set_ylabel("f(alpha)")
        spectra_ax.legend(frameon=False, fontsize=8)

        all_epochs = sorted(records)
        widths = [records[e]["neuromfa"]["spectrum_width"] for e in all_epochs if records[e].get("neuromfa")]
        peaks = [records[e]["neuromfa"]["alpha_peak"] for e in all_epochs if records[e].get("neuromfa")]
        metric_epochs = [e for e in all_epochs if records[e].get("neuromfa")]
        metric_ax.plot(metric_epochs, widths, color="#2a6fbb", label="Spectrum width", linewidth=2)
        metric_ax.plot(metric_epochs, peaks, color="#d97904", label="Alpha peak", linewidth=2)
        metric_ax.set_xlabel("Epoch")
        metric_ax.set_ylabel("Metric value")
        metric_ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Figure 3. NeuroMFA Spectra and Structural Shifts Over Training", fontsize=14)
    return _save(fig, output_dir / f"figure3_neuromfa_spectra_over_training.{fmt}")


def plot_structural_metrics_vs_performance(plt, output_dir: Path, fmt: str) -> Path:
    final_df = pd.read_csv("results/experiment1_cross_session_full_e100/tables/experiment1_per_run.csv")
    dyn = pd.read_csv("results/experiment1_cross_session_full_e100/dynamics/experiment1_dynamics_features.csv")
    df = final_df.merge(
        dyn[["subject", "model", "seed", "mean_r2_early_slope_1_20"]],
        on=["subject", "model", "seed"],
        how="left",
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.7))
    panels = [
        ("weight_spectrum_width", "Spectrum width", "test_balanced_accuracy", "Test balanced accuracy"),
        ("weight_alpha_peak", "Alpha peak", "test_balanced_accuracy", "Test balanced accuracy"),
        (
            "mean_r2_early_slope_1_20",
            "Early mean R2 slope",
            "generalization_gap_balanced_accuracy",
            "Generalization gap",
        ),
    ]
    for ax, (xcol, xlabel, ycol, ylabel) in zip(axes, panels):
        for model, model_df in df.groupby("model"):
            ax.scatter(
                model_df[xcol],
                model_df[ycol],
                s=32,
                alpha=0.78,
                color=MODEL_COLORS[model],
                label=MODEL_LABELS[model],
                edgecolor="white",
                linewidth=0.35,
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{xlabel} vs {ylabel}")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Figure 4. Structural Metrics vs Held-Out Performance", fontsize=14)
    return _save(fig, output_dir / f"figure4_structural_metrics_vs_performance.{fmt}")


def plot_model_selection_improvement(plt, output_dir: Path, fmt: str) -> Path:
    seed = pd.read_csv("results/experiment1_cross_session_full_e100/dynamics/experiment1_dynamics_seed_selection_summary.csv")
    calibration = pd.read_csv("results/experiment3_calibration_full/tables/experiment3_calibration_by_fraction.csv")
    channel_masking = pd.read_csv(
        "results/experiment1_cross_session_full_e100/controls/channel_masking/channel_masking_summary.csv"
    )

    strategies = [
        "validation_epoch20_only",
        "validation_epoch20_plus_spectrum_width_change_1_20",
        "mean_r2_early_slope_1_20_only",
    ]
    seed_plot = seed[seed["strategy"].isin(strategies)].copy()
    seed_plot["label"] = seed_plot["strategy"].map(_clean_strategy)
    seed_plot = seed_plot.sort_values("mean_selected_test_balanced_accuracy")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))

    axes[0].barh(
        np.arange(len(seed_plot)),
        seed_plot["mean_selected_test_balanced_accuracy"],
        color="#2a6fbb",
    )
    axes[0].axvline(seed_plot["mean_seed_test_balanced_accuracy"].iloc[0], color="#777777", linestyle="--", label="Mean seed")
    axes[0].axvline(seed_plot["mean_oracle_best_test_balanced_accuracy"].iloc[0], color="#222222", linestyle=":", label="Oracle")
    axes[0].set_yticks(np.arange(len(seed_plot)), seed_plot["label"])
    axes[0].set_xlabel("Selected test BA")
    axes[0].set_title("Model/seed selection")
    axes[0].legend(frameon=False, fontsize=8)

    for model in ["eegnet", "deep4net"]:
        sub = calibration[calibration["model"] == model].sort_values("calibration_fraction")
        axes[1].plot(
            sub["calibration_fraction"] * 100,
            sub["mean_target_test_balanced_accuracy"],
            marker="o",
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
    axes[1].set_xlabel("Calibration data (%)")
    axes[1].set_ylabel("Target test BA")
    axes[1].set_title("Calibration efficiency")
    axes[1].legend(frameon=False, fontsize=8)

    for strategy in strategies:
        sub = channel_masking[channel_masking["strategy"] == strategy].sort_values("mask_fraction")
        axes[2].errorbar(
            sub["mask_fraction"] * 100,
            sub["mean_balanced_accuracy"],
            yerr=sub["sem_balanced_accuracy"],
            marker="o",
            linewidth=2,
            capsize=2.5,
            label=_clean_strategy(strategy),
        )
    axes[2].axhline(0.25, color="#555555", linestyle="--", linewidth=1)
    axes[2].set_xlabel("Masked EEG channels (%)")
    axes[2].set_ylabel("Balanced accuracy")
    axes[2].set_title("Channel-masking robustness")
    axes[2].legend(frameon=False, fontsize=8)

    fig.suptitle("Figure 5. Practical Selection, Calibration, and Robustness Outcomes", fontsize=14)
    return _save(fig, output_dir / f"figure5_model_selection_improvement.{fmt}")


def _grouped_subject_bars(ax, df: pd.DataFrame, *, include_csp: bool) -> None:
    subjects = sorted(int(s) for s in df["held_out_subject"].unique())
    models = ["csp_lda", "eegnet", "shallowconvnet", "deep4net"] if include_csp else ["eegnet", "deep4net"]
    width = 0.76 / len(models)
    x = np.arange(len(subjects))
    for idx, model in enumerate(models):
        sub = df[df["model"] == model].set_index("held_out_subject")
        values = [sub.loc[s, "mean_ba"] if s in sub.index else np.nan for s in subjects]
        errors = [sub.loc[s, "sem_ba"] if s in sub.index else 0.0 for s in subjects]
        offset = (idx - (len(models) - 1) / 2) * width
        ax.bar(
            x + offset,
            values,
            width,
            yerr=errors,
            capsize=1.8,
            color=MODEL_COLORS[model],
            label=MODEL_LABELS[model],
        )
    ax.axhline(0.25, color="#555555", linestyle="--", linewidth=1.0, label="Chance")
    ax.set_ylabel("Balanced accuracy")
    ax.set_xticks(x, [str(s) for s in subjects])
    ax.legend(frameon=False, fontsize=8, ncols=len(models) + 1)


def _load_csp_baseline() -> pd.DataFrame:
    all_subject_path = Path("results/bnci_csp_baseline_all_subjects/tables/csp_lda_per_subject.csv")
    if all_subject_path.exists():
        csp = pd.read_csv(all_subject_path)
        return pd.DataFrame(
            {
                "held_out_subject": csp["subject"].astype(int),
                "model": "csp_lda",
                "mean_ba": csp["test_balanced_accuracy"].astype(float),
                "sem_ba": 0.0,
            }
        )
    path = Path("results/bnci_csp_baseline_s1/subject_01_summary.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(
        [
            {
                "held_out_subject": 1,
                "model": "csp_lda",
                "mean_ba": float(payload["test"]["balanced_accuracy"]),
                "sem_ba": 0.0,
            }
        ]
    )


def _load_epoch_records(path: Path) -> dict[int, dict]:
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("neuromfa"):
            records[int(row["epoch"])] = row
    return records


def _set_style(plt) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.24,
            "grid.linewidth": 0.6,
        }
    )


def _save(fig, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _sem(values: pd.Series) -> float:
    return float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0


def _model_order(df: pd.DataFrame, column: str) -> pd.DataFrame:
    order = {"deep4net": 0, "eegnet": 1, "shallowconvnet": 2}
    return df.assign(_order=df[column].map(order)).sort_values("_order").drop(columns="_order")


def _clean_strategy(value: str) -> str:
    labels = {
        "validation_epoch20_plus_spectrum_width_change_1_20": "Validation + NeuroMFA",
        "lowest_validation_loss_epoch20": "Validation loss",
        "validation_epoch20_only": "Validation BA",
        "mean_r2_early_slope_1_20_only": "NeuroMFA only",
    }
    return labels.get(value, value.replace("_", " "))


if __name__ == "__main__":
    main()
