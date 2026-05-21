from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from neuromfabci.graphs import build_weight_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.train.train import set_seed
from neuromfabci.utils import json_safe


METRICS = ["spectrum_width", "alpha_peak", "mean_r2"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute random-initialization NeuroMFA controls for Experiment 1.")
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "controls" / "random_initialization"
    output_dir.mkdir(parents=True, exist_ok=True)

    final_df = load_final_summary(experiment_root / "summary.jsonl")
    random_df = compute_random_initialization_metrics(final_df)
    random_df.to_csv(output_dir / "experiment1_random_initialization_metrics.csv", index=False)

    features = summarize_random_vs_trained(final_df, random_df)
    features.to_csv(output_dir / "experiment1_random_initialization_features.csv", index=False)

    by_model = summarize_by_model(features)
    by_model.to_csv(output_dir / "experiment1_random_initialization_by_model.csv", index=False)

    correlations = compute_correlations(features)
    correlations.to_csv(output_dir / "experiment1_random_initialization_correlations.csv", index=False)

    report = {
        "experiment_root": str(experiment_root),
        "n_runs": int(len(final_df)),
        "subjects": sorted(int(value) for value in final_df["subject"].unique().tolist()),
        "models": sorted(str(value) for value in final_df["model"].unique().tolist()),
        "seeds": sorted(int(value) for value in final_df["seed"].unique().tolist()),
        "by_model": by_model.to_dict(orient="records"),
        "top_random_correlation": _top_correlation(correlations, "random"),
        "top_trained_minus_random_correlation": _top_correlation(correlations, "trained_minus_random"),
    }
    (output_dir / "experiment1_random_initialization_report.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def load_final_summary(path: Path) -> pd.DataFrame:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
        weight = record.get("last_weight_neuromfa") or {}
        metadata = record.get("metadata") or {}
        rows.append(
            {
                "subject": int(record["subject"]),
                "model": record["model"],
                "seed": int(record["seed"]),
                "epochs": int(record["epochs"]),
                "n_channels": int(metadata.get("n_channels", 22)),
                "n_outputs": int(metadata.get("n_outputs", 4)),
                "n_times": int(metadata.get("window_size_samples", 400)),
                "validation_balanced_accuracy": record["final_validation"]["balanced_accuracy"],
                "test_balanced_accuracy": record["test"]["balanced_accuracy"],
                "trained_spectrum_width": weight.get("spectrum_width"),
                "trained_alpha_peak": weight.get("alpha_peak"),
                "trained_mean_r2": weight.get("mean_r2"),
                "run_dir": record["run_dir"],
            }
        )
    return pd.DataFrame(rows)


def compute_random_initialization_metrics(final_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for idx, record in enumerate(final_df.to_dict(orient="records")):
        set_seed(int(record["seed"]))
        model = build_model(
            ModelConfig(
                name=str(record["model"]),
                n_channels=int(record["n_channels"]),
                n_outputs=int(record["n_outputs"]),
                n_times=int(record["n_times"]),
            )
        )
        graph = build_weight_nin(model.cpu(), include_inputs=True)
        metrics = compute_neuromfa_metrics(graph, symmetrize=True).to_dict()
        rows.append(
            {
                "subject": int(record["subject"]),
                "model": str(record["model"]),
                "seed": int(record["seed"]),
                "spectrum_width": metrics.get("spectrum_width"),
                "alpha_peak": metrics.get("alpha_peak"),
                "mean_r2": metrics.get("mean_r2"),
                "n_nodes": metrics.get("n_nodes"),
                "n_edges": metrics.get("n_edges"),
            }
        )
        if (idx + 1) % 25 == 0:
            print(f"Computed random-initialization controls: {idx + 1}", flush=True)
    return pd.DataFrame(rows)


def summarize_random_vs_trained(final_df: pd.DataFrame, random_df: pd.DataFrame) -> pd.DataFrame:
    random_prefixed = random_df.rename(columns={metric: f"random_{metric}" for metric in METRICS})
    merged = final_df.merge(random_prefixed, on=["subject", "model", "seed"], how="left")
    for metric in METRICS:
        merged[f"{metric}_trained_minus_random"] = merged[f"trained_{metric}"] - merged[f"random_{metric}"]
    return merged


def summarize_by_model(features: pd.DataFrame) -> pd.DataFrame:
    aggregations = {
        "runs": ("test_balanced_accuracy", "count"),
        "mean_test_balanced_accuracy": ("test_balanced_accuracy", "mean"),
    }
    for metric in METRICS:
        aggregations[f"mean_trained_{metric}"] = (f"trained_{metric}", "mean")
        aggregations[f"mean_random_{metric}"] = (f"random_{metric}", "mean")
        aggregations[f"mean_{metric}_trained_minus_random"] = (f"{metric}_trained_minus_random", "mean")
    return features.groupby("model", as_index=False).agg(**aggregations).sort_values("model")


def compute_correlations(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        for column, kind in [
            (f"trained_{metric}", "trained"),
            (f"random_{metric}", "random"),
            (f"{metric}_trained_minus_random", "trained_minus_random"),
        ]:
            rows.extend(_correlation_rows(features, column=column, kind=kind, metric=metric, scope="overall"))
            for model, model_df in features.groupby("model"):
                rows.extend(_correlation_rows(model_df, column=column, kind=kind, metric=metric, scope=f"model:{model}"))
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values("spearman_abs", ascending=False)


def _correlation_rows(df: pd.DataFrame, *, column: str, kind: str, metric: str, scope: str) -> list[dict]:
    x = pd.to_numeric(df[column], errors="coerce")
    y = pd.to_numeric(df["test_balanced_accuracy"], errors="coerce")
    valid = x.notna() & y.notna()
    if valid.sum() < 6 or x[valid].nunique() < 2 or y[valid].nunique() < 2:
        return []
    pearson = pearsonr(x[valid], y[valid])
    spearman = spearmanr(x[valid], y[valid])
    return [
        {
            "scope": scope,
            "predictor_kind": kind,
            "metric": metric,
            "predictor": column,
            "n": int(valid.sum()),
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
            "spearman_r": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
            "spearman_abs": abs(float(spearman.statistic)),
        }
    ]


def _top_correlation(correlations: pd.DataFrame, predictor_kind: str) -> dict:
    if correlations.empty:
        return {}
    df = correlations[correlations["predictor_kind"] == predictor_kind]
    if df.empty:
        return {}
    return df.sort_values("spearman_abs", ascending=False).iloc[0].to_dict()


if __name__ == "__main__":
    main()
