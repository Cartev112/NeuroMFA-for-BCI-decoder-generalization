from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler


NEUROMFA_METRICS = [
    "spectrum_width",
    "alpha_peak",
    "asymmetry",
    "mean_r2",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Section 14 statistical analysis for Experiment 1.")
    parser.add_argument("experiment_root", help="Experiment 1 root containing summary.jsonl and per-run metrics.jsonl files.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 5, 10, 20, 50, 100])
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "statistics"
    output_dir.mkdir(parents=True, exist_ok=True)

    final_df = load_final_summary(experiment_root / "summary.jsonl")
    checkpoint_df = load_checkpoint_metrics(final_df)
    checkpoint_df.to_csv(output_dir / "experiment1_checkpoint_metrics.csv", index=False)

    selected_epochs = [epoch for epoch in args.epochs if epoch in set(checkpoint_df["epoch"])]
    correlations = compute_correlations(checkpoint_df, selected_epochs)
    correlations.to_csv(output_dir / "experiment1_neuromfa_correlations.csv", index=False)

    partial = compute_partial_regressions(final_df)
    partial.to_csv(output_dir / "experiment1_partial_regressions.csv", index=False)

    selection = compute_seed_selection(checkpoint_df, epoch=20)
    selection.to_csv(output_dir / "experiment1_seed_selection_epoch20.csv", index=False)
    selection_summary = summarize_selection(selection)
    selection_summary.to_csv(output_dir / "experiment1_seed_selection_epoch20_summary.csv", index=False)

    report = {
        "n_final_runs": int(len(final_df)),
        "n_epoch_rows": int(len(checkpoint_df)),
        "n_neuromfa_rows": int(checkpoint_df["spectrum_width"].notna().sum()),
        "selected_epochs": selected_epochs,
        "best_model_mean_test_balanced_accuracy": _best_model(final_df),
        "strongest_overall_spearman": _top_correlation(correlations, scope="overall", method="spearman"),
        "partial_regression_rows": int(len(partial)),
        "selection_summary": selection_summary.to_dict(orient="records"),
    }
    (output_dir / "experiment1_statistics_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2, sort_keys=True))


def load_final_summary(path: Path) -> pd.DataFrame:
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
                "validation_balanced_accuracy": record["final_validation"]["balanced_accuracy"],
                "validation_loss": record["final_validation"]["loss"],
                "test_balanced_accuracy": record["test"]["balanced_accuracy"],
                "test_macro_f1": record["test"]["macro_f1"],
                "test_cohen_kappa": record["test"]["cohen_kappa"],
                "generalization_gap_balanced_accuracy": record["generalization_gap_balanced_accuracy"],
                "spectrum_width": weight.get("spectrum_width"),
                "alpha_peak": weight.get("alpha_peak"),
                "asymmetry": weight.get("asymmetry"),
                "mean_r2": weight.get("mean_r2"),
                "run_dir": record["run_dir"],
            }
        )
    return pd.DataFrame(rows)


def load_checkpoint_metrics(final_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for record in final_df.to_dict(orient="records"):
        metrics_path = Path(record["run_dir"]) / "metrics.jsonl"
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            checkpoint = json.loads(line)
            neuromfa = checkpoint.get("neuromfa") or {}
            validation = checkpoint.get("validation") or {}
            train = checkpoint.get("train") or {}
            rows.append(
                {
                    "subject": record["subject"],
                    "model": record["model"],
                    "seed": record["seed"],
                    "epoch": int(checkpoint["epoch"]),
                    "train_balanced_accuracy": train.get("balanced_accuracy"),
                    "validation_balanced_accuracy": validation.get("balanced_accuracy"),
                    "validation_loss": validation.get("loss"),
                    "test_balanced_accuracy": record["test_balanced_accuracy"],
                    "test_macro_f1": record["test_macro_f1"],
                    "generalization_gap_balanced_accuracy": record["validation_balanced_accuracy"] - record["test_balanced_accuracy"],
                    "spectrum_width": neuromfa.get("spectrum_width"),
                    "alpha_peak": neuromfa.get("alpha_peak"),
                    "asymmetry": neuromfa.get("asymmetry"),
                    "mean_r2": neuromfa.get("mean_r2"),
                    "n_nodes": neuromfa.get("n_nodes"),
                    "n_edges": neuromfa.get("n_edges"),
                    "run_dir": record["run_dir"],
                }
            )
    return pd.DataFrame(rows)


def compute_correlations(checkpoint_df: pd.DataFrame, epochs: Iterable[int]) -> pd.DataFrame:
    rows = []
    for epoch in epochs:
        epoch_df = checkpoint_df[checkpoint_df["epoch"] == epoch]
        rows.extend(_correlation_rows(epoch_df, epoch=epoch, scope="overall"))
        for model, model_df in epoch_df.groupby("model"):
            rows.extend(_correlation_rows(model_df, epoch=epoch, scope=f"model:{model}"))
    return pd.DataFrame(rows)


def _correlation_rows(df: pd.DataFrame, *, epoch: int, scope: str) -> list[dict]:
    rows = []
    for metric in NEUROMFA_METRICS + ["validation_balanced_accuracy", "validation_loss"]:
        x = pd.to_numeric(df[metric], errors="coerce")
        y = pd.to_numeric(df["test_balanced_accuracy"], errors="coerce")
        valid = x.notna() & y.notna()
        if valid.sum() < 3:
            continue
        if x[valid].nunique() < 2 or y[valid].nunique() < 2:
            continue
        pearson = pearsonr(x[valid], y[valid])
        spearman = spearmanr(x[valid], y[valid])
        rows.append(
            {
                "epoch": epoch,
                "scope": scope,
                "metric": metric,
                "n": int(valid.sum()),
                "pearson_r": float(pearson.statistic),
                "pearson_p": float(pearson.pvalue),
                "spearman_r": float(spearman.statistic),
                "spearman_p": float(spearman.pvalue),
            }
        )
    return rows


def compute_partial_regressions(final_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in NEUROMFA_METRICS:
        cols = [
            "test_balanced_accuracy",
            "validation_balanced_accuracy",
            "subject",
            "model",
            "seed",
            metric,
        ]
        df = final_df[cols].copy()
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
        df = df.dropna()
        if len(df) < 20:
            continue
        df[f"z_{metric}"] = StandardScaler().fit_transform(df[[metric]])
        formula = (
            f"test_balanced_accuracy ~ validation_balanced_accuracy + z_{metric} "
            "+ C(model) + C(subject) + C(seed)"
        )
        fit = smf.ols(formula, data=df).fit(cov_type="HC3")
        rows.append(
            {
                "metric": metric,
                "n": int(len(df)),
                "coef": float(fit.params.get(f"z_{metric}", np.nan)),
                "p_value": float(fit.pvalues.get(f"z_{metric}", np.nan)),
                "r_squared": float(fit.rsquared),
                "adj_r_squared": float(fit.rsquared_adj),
                "validation_coef": float(fit.params.get("validation_balanced_accuracy", np.nan)),
                "validation_p_value": float(fit.pvalues.get("validation_balanced_accuracy", np.nan)),
            }
        )
    return pd.DataFrame(rows).sort_values("p_value")


def compute_seed_selection(checkpoint_df: pd.DataFrame, *, epoch: int = 20) -> pd.DataFrame:
    df = checkpoint_df[checkpoint_df["epoch"] == epoch].copy()
    rows = []
    for (subject, model), group in df.groupby(["subject", "model"]):
        group = group.copy()
        group["validation_plus_width"] = _z(group["validation_balanced_accuracy"]) + _z(group["spectrum_width"])
        group["validation_plus_alpha_peak"] = _z(group["validation_balanced_accuracy"]) + _z(group["alpha_peak"])
        strategies = {
            "validation_only": "validation_balanced_accuracy",
            "lowest_validation_loss": "validation_loss",
            "neuromfa_width_only": "spectrum_width",
            "neuromfa_alpha_peak_only": "alpha_peak",
            "validation_plus_width": "validation_plus_width",
            "validation_plus_alpha_peak": "validation_plus_alpha_peak",
        }
        for strategy, column in strategies.items():
            ascending = strategy == "lowest_validation_loss"
            selected = group.sort_values(column, ascending=ascending).iloc[0]
            rows.append(
                {
                    "epoch": epoch,
                    "subject": int(subject),
                    "model": model,
                    "strategy": strategy,
                    "selected_seed": int(selected["seed"]),
                    "selected_score": float(selected[column]),
                    "selected_test_balanced_accuracy": float(selected["test_balanced_accuracy"]),
                    "oracle_best_test_balanced_accuracy": float(group["test_balanced_accuracy"].max()),
                    "mean_seed_test_balanced_accuracy": float(group["test_balanced_accuracy"].mean()),
                }
            )
    return pd.DataFrame(rows)


def summarize_selection(selection_df: pd.DataFrame) -> pd.DataFrame:
    return (
        selection_df.groupby("strategy", as_index=False)
        .agg(
            groups=("selected_test_balanced_accuracy", "count"),
            mean_selected_test_balanced_accuracy=("selected_test_balanced_accuracy", "mean"),
            mean_oracle_best_test_balanced_accuracy=("oracle_best_test_balanced_accuracy", "mean"),
            mean_seed_test_balanced_accuracy=("mean_seed_test_balanced_accuracy", "mean"),
        )
        .sort_values("mean_selected_test_balanced_accuracy", ascending=False)
    )


def _z(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def _best_model(final_df: pd.DataFrame) -> dict:
    by_model = (
        final_df.groupby("model", as_index=False)["test_balanced_accuracy"]
        .mean()
        .sort_values("test_balanced_accuracy", ascending=False)
    )
    best = by_model.iloc[0]
    return {
        "model": best["model"],
        "mean_test_balanced_accuracy": float(best["test_balanced_accuracy"]),
    }


def _top_correlation(correlations: pd.DataFrame, *, scope: str, method: str) -> dict:
    filtered = correlations[
        (correlations["scope"] == scope)
        & (correlations["metric"].isin(NEUROMFA_METRICS))
    ].copy()
    if filtered.empty:
        return {}
    column = f"{method}_r"
    filtered["abs_r"] = filtered[column].abs()
    row = filtered.sort_values("abs_r", ascending=False).iloc[0]
    return {
        "epoch": int(row["epoch"]),
        "metric": row["metric"],
        "r": float(row[column]),
        "p": float(row[f"{method}_p"]),
        "n": int(row["n"]),
    }


if __name__ == "__main__":
    main()
