from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler


DYNAMIC_METRICS = ["spectrum_width", "alpha_peak", "mean_r2"]
FEATURE_SUFFIXES = [
    "initial",
    "final",
    "change_1_20",
    "change_1_100",
    "relative_change_1_100",
    "early_slope_1_20",
    "late_slope_50_100",
    "auc_1_100",
    "stability_std_80_100",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze NeuroMFA training-dynamics features for Experiment 1.")
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "dynamics"
    output_dir.mkdir(parents=True, exist_ok=True)

    final_df = load_final_summary(experiment_root / "summary.jsonl")
    checkpoint_df = load_checkpoint_metrics(final_df)
    dynamics_df = build_dynamics_features(checkpoint_df, final_df)
    dynamics_df.to_csv(output_dir / "experiment1_dynamics_features.csv", index=False)

    correlations = compute_dynamics_correlations(dynamics_df)
    correlations.to_csv(output_dir / "experiment1_dynamics_correlations.csv", index=False)

    partial = compute_dynamics_partial_regressions(dynamics_df)
    partial.to_csv(output_dir / "experiment1_dynamics_partial_regressions.csv", index=False)

    selection = compute_dynamics_seed_selection(dynamics_df)
    selection.to_csv(output_dir / "experiment1_dynamics_seed_selection.csv", index=False)
    selection_summary = summarize_selection(selection)
    selection_summary.to_csv(output_dir / "experiment1_dynamics_seed_selection_summary.csv", index=False)

    report = {
        "n_runs": int(len(dynamics_df)),
        "n_features": int(len([c for c in dynamics_df.columns if any(c.startswith(f'{m}_') for m in DYNAMIC_METRICS)])),
        "top_spearman": _top_result(correlations, "spearman_r"),
        "top_partial": _top_partial(partial),
        "selection_summary": selection_summary.to_dict(orient="records"),
    }
    (output_dir / "experiment1_dynamics_summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def load_final_summary(path: Path) -> pd.DataFrame:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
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
            if neuromfa.get("spectrum_width") is None:
                continue
            rows.append(
                {
                    "subject": record["subject"],
                    "model": record["model"],
                    "seed": record["seed"],
                    "epoch": int(checkpoint["epoch"]),
                    "spectrum_width": neuromfa.get("spectrum_width"),
                    "alpha_peak": neuromfa.get("alpha_peak"),
                    "mean_r2": neuromfa.get("mean_r2"),
                    "validation_balanced_accuracy": validation.get("balanced_accuracy"),
                    "validation_loss": validation.get("loss"),
                    "run_dir": record["run_dir"],
                }
            )
    return pd.DataFrame(rows)


def build_dynamics_features(checkpoint_df: pd.DataFrame, final_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in checkpoint_df.groupby(["subject", "model", "seed", "run_dir"]):
        subject, model, seed, run_dir = keys
        group = group.sort_values("epoch")
        row = {
            "subject": int(subject),
            "model": model,
            "seed": int(seed),
            "run_dir": run_dir,
            "validation_balanced_accuracy_epoch20": _value_at_or_nearest(
                group.set_index("epoch")["validation_balanced_accuracy"].sort_index(),
                20,
            ),
            "validation_loss_epoch20": _value_at_or_nearest(
                group.set_index("epoch")["validation_loss"].sort_index(),
                20,
            ),
        }
        for metric in DYNAMIC_METRICS:
            series = group[["epoch", metric]].dropna()
            row.update(_features_for_metric(metric, series))
        rows.append(row)
    features = pd.DataFrame(rows)
    return features.merge(
        final_df.drop(columns=["run_dir"]),
        on=["subject", "model", "seed"],
        how="left",
    )


def _features_for_metric(metric: str, series: pd.DataFrame) -> dict:
    values = series.set_index("epoch")[metric].sort_index()
    result = {}
    result[f"{metric}_initial"] = _value_at_or_nearest(values, 1)
    result[f"{metric}_final"] = values.iloc[-1] if len(values) else np.nan
    result[f"{metric}_change_1_20"] = _value_at_or_nearest(values, 20) - result[f"{metric}_initial"]
    result[f"{metric}_change_1_100"] = result[f"{metric}_final"] - result[f"{metric}_initial"]
    denom = abs(result[f"{metric}_initial"]) + 1e-8
    result[f"{metric}_relative_change_1_100"] = result[f"{metric}_change_1_100"] / denom
    result[f"{metric}_early_slope_1_20"] = _slope(values, 1, 20)
    result[f"{metric}_late_slope_50_100"] = _slope(values, 50, 100)
    result[f"{metric}_auc_1_100"] = _auc(values, 1, 100)
    result[f"{metric}_stability_std_80_100"] = _window(values, 80, 100).std(ddof=0)
    return result


def compute_dynamics_correlations(dynamics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    features = _dynamic_feature_names(dynamics_df)
    for feature in features:
        rows.extend(_correlation_rows(dynamics_df, feature, scope="overall"))
        for model, model_df in dynamics_df.groupby("model"):
            rows.extend(_correlation_rows(model_df, feature, scope=f"model:{model}"))
    return pd.DataFrame(rows).sort_values("spearman_abs", ascending=False)


def _correlation_rows(df: pd.DataFrame, feature: str, *, scope: str) -> list[dict]:
    x = pd.to_numeric(df[feature], errors="coerce")
    y = pd.to_numeric(df["test_balanced_accuracy"], errors="coerce")
    valid = x.notna() & y.notna()
    if valid.sum() < 3 or x[valid].nunique() < 2 or y[valid].nunique() < 2:
        return []
    pearson = pearsonr(x[valid], y[valid])
    spearman = spearmanr(x[valid], y[valid])
    return [
        {
            "scope": scope,
            "feature": feature,
            "n": int(valid.sum()),
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
            "spearman_r": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
            "spearman_abs": abs(float(spearman.statistic)),
        }
    ]


def compute_dynamics_partial_regressions(dynamics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in _dynamic_feature_names(dynamics_df):
        df = dynamics_df[
            [
                "test_balanced_accuracy",
                "validation_balanced_accuracy",
                "subject",
                "model",
                "seed",
                feature,
            ]
        ].copy()
        df[feature] = pd.to_numeric(df[feature], errors="coerce")
        df = df.dropna()
        if len(df) < 30 or df[feature].nunique() < 2:
            continue
        df[f"z_feature"] = StandardScaler().fit_transform(df[[feature]])
        formula = "test_balanced_accuracy ~ validation_balanced_accuracy + z_feature + C(model) + C(subject) + C(seed)"
        fit = smf.ols(formula, data=df).fit(cov_type="HC3")
        rows.append(
            {
                "feature": feature,
                "n": int(len(df)),
                "coef": float(fit.params.get("z_feature", np.nan)),
                "p_value": float(fit.pvalues.get("z_feature", np.nan)),
                "r_squared": float(fit.rsquared),
                "adj_r_squared": float(fit.rsquared_adj),
            }
        )
    return pd.DataFrame(rows).sort_values("p_value")


def compute_dynamics_seed_selection(dynamics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # Use the strongest simple dynamics candidates plus validation combinations.
    candidates = [
        "spectrum_width_early_slope_1_20",
        "spectrum_width_change_1_20",
        "alpha_peak_early_slope_1_20",
        "alpha_peak_change_1_20",
        "mean_r2_early_slope_1_20",
    ]
    for (subject, model), group in dynamics_df.groupby(["subject", "model"]):
        group = group.copy()
        strategies = {
            "validation_epoch20_only": "validation_balanced_accuracy_epoch20",
            "lowest_validation_loss_epoch20": "validation_loss_epoch20",
        }
        for candidate in candidates:
            if candidate in group:
                strategies[f"{candidate}_only"] = candidate
                group[f"validation_epoch20_plus_{candidate}"] = (
                    _z(group["validation_balanced_accuracy_epoch20"]) + _z(group[candidate])
                )
                strategies[f"validation_epoch20_plus_{candidate}"] = f"validation_epoch20_plus_{candidate}"
        for strategy, column in strategies.items():
            if group[column].isna().all():
                continue
            ascending = strategy == "lowest_validation_loss_epoch20"
            selected = group.sort_values(column, ascending=ascending).iloc[0]
            rows.append(
                {
                    "subject": int(subject),
                    "model": model,
                    "strategy": strategy,
                    "selected_seed": int(selected["seed"]),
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


def _dynamic_feature_names(df: pd.DataFrame) -> list[str]:
    names = []
    for metric in DYNAMIC_METRICS:
        for suffix in FEATURE_SUFFIXES:
            name = f"{metric}_{suffix}"
            if name in df.columns:
                names.append(name)
    return names


def _value_at_or_nearest(values: pd.Series, epoch: int) -> float:
    if epoch in values.index:
        return float(values.loc[epoch])
    nearest_idx = int(np.argmin(np.abs(values.index.to_numpy() - epoch)))
    return float(values.iloc[nearest_idx])


def _window(values: pd.Series, start: int, end: int) -> pd.Series:
    return values[(values.index >= start) & (values.index <= end)]


def _slope(values: pd.Series, start: int, end: int) -> float:
    window = _window(values, start, end).dropna()
    if len(window) < 2:
        return np.nan
    slope, _ = np.polyfit(window.index.to_numpy(dtype=float), window.to_numpy(dtype=float), 1)
    return float(slope)


def _auc(values: pd.Series, start: int, end: int) -> float:
    window = _window(values, start, end).dropna()
    if len(window) < 2:
        return np.nan
    return float(np.trapezoid(window.to_numpy(dtype=float), window.index.to_numpy(dtype=float)))


def _z(series: pd.Series) -> pd.Series:
    std = series.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - series.mean()) / std


def _top_result(df: pd.DataFrame, column: str) -> dict:
    if df.empty:
        return {}
    row = df.sort_values(column if column != "spearman_r" else "spearman_abs", ascending=False).iloc[0]
    return row.to_dict()


def _top_partial(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}
    return df.sort_values("p_value").iloc[0].to_dict()


if __name__ == "__main__":
    main()
