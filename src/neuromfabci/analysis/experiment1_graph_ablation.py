from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from neuromfabci.graphs import build_weight_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.utils import json_safe


METRICS = ["spectrum_width", "alpha_peak", "mean_r2"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Graph A filter-only and Graph B input-augmented weight NINs.")
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "graph_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    final_df = load_final_summary(experiment_root / "summary.jsonl")
    per_run = compute_graph_ablation(final_df, device=args.device)
    per_run.to_csv(output_dir / "experiment1_graph_ablation_per_run.csv", index=False)

    by_model = summarize_by_model(per_run)
    by_model.to_csv(output_dir / "experiment1_graph_ablation_by_model.csv", index=False)

    correlations = compute_correlations(per_run)
    correlations.to_csv(output_dir / "experiment1_graph_ablation_correlations.csv", index=False)

    report = {
        "experiment_root": str(experiment_root),
        "n_runs": int(len(per_run)),
        "models": sorted(str(value) for value in per_run["model"].unique().tolist()),
        "subjects": sorted(int(value) for value in per_run["subject"].unique().tolist()),
        "seeds": sorted(int(value) for value in per_run["seed"].unique().tolist()),
        "by_model": by_model.to_dict(orient="records"),
        "top_graph_a_correlation": _top_correlation(correlations, "graph_a_filter_only"),
        "top_graph_b_correlation": _top_correlation(correlations, "graph_b_input_augmented"),
        "top_graph_b_minus_a_correlation": _top_correlation(correlations, "graph_b_minus_a"),
    }
    (output_dir / "experiment1_graph_ablation_report.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def load_final_summary(path: Path) -> pd.DataFrame:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for record in records:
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
                "run_dir": record["run_dir"],
            }
        )
    return pd.DataFrame(rows)


def compute_graph_ablation(final_df: pd.DataFrame, *, device: str) -> pd.DataFrame:
    rows = []
    for idx, record in enumerate(final_df.to_dict(orient="records")):
        checkpoint_path = Path(record["run_dir"]) / "checkpoints" / f"epoch_{int(record['epochs']):03d}.pt"
        if not checkpoint_path.exists():
            checkpoint_path = _last_checkpoint_path(Path(record["run_dir"]) / "metrics.jsonl")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model = build_model(
            ModelConfig(
                name=str(record["model"]),
                n_channels=int(record["n_channels"]),
                n_outputs=int(record["n_outputs"]),
                n_times=int(record["n_times"]),
            )
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.cpu()

        graph_a = compute_neuromfa_metrics(
            build_weight_nin(model, include_inputs=False),
            symmetrize=True,
        ).to_dict()
        graph_b = compute_neuromfa_metrics(
            build_weight_nin(model, include_inputs=True),
            symmetrize=True,
        ).to_dict()
        row = {
            "subject": int(record["subject"]),
            "model": str(record["model"]),
            "seed": int(record["seed"]),
            "epochs": int(record["epochs"]),
            "validation_balanced_accuracy": float(record["validation_balanced_accuracy"]),
            "test_balanced_accuracy": float(record["test_balanced_accuracy"]),
            "checkpoint_path": str(checkpoint_path),
            "graph_a_n_nodes": graph_a.get("n_nodes"),
            "graph_a_n_edges": graph_a.get("n_edges"),
            "graph_b_n_nodes": graph_b.get("n_nodes"),
            "graph_b_n_edges": graph_b.get("n_edges"),
        }
        for metric in METRICS:
            row[f"graph_a_{metric}"] = graph_a.get(metric)
            row[f"graph_b_{metric}"] = graph_b.get(metric)
            row[f"graph_b_minus_a_{metric}"] = _as_float(graph_b.get(metric)) - _as_float(graph_a.get(metric))
        rows.append(row)
        if (idx + 1) % 25 == 0:
            print(f"Computed graph ablation runs: {idx + 1}", flush=True)
    return pd.DataFrame(rows)


def summarize_by_model(per_run: pd.DataFrame) -> pd.DataFrame:
    aggregations = {
        "runs": ("test_balanced_accuracy", "count"),
        "mean_test_balanced_accuracy": ("test_balanced_accuracy", "mean"),
        "mean_graph_a_n_nodes": ("graph_a_n_nodes", "mean"),
        "mean_graph_b_n_nodes": ("graph_b_n_nodes", "mean"),
        "mean_graph_a_n_edges": ("graph_a_n_edges", "mean"),
        "mean_graph_b_n_edges": ("graph_b_n_edges", "mean"),
    }
    for metric in METRICS:
        aggregations[f"mean_graph_a_{metric}"] = (f"graph_a_{metric}", "mean")
        aggregations[f"mean_graph_b_{metric}"] = (f"graph_b_{metric}", "mean")
        aggregations[f"mean_graph_b_minus_a_{metric}"] = (f"graph_b_minus_a_{metric}", "mean")
    return per_run.groupby("model", as_index=False).agg(**aggregations).sort_values("model")


def compute_correlations(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        for prefix, kind in [
            ("graph_a", "graph_a_filter_only"),
            ("graph_b", "graph_b_input_augmented"),
            ("graph_b_minus_a", "graph_b_minus_a"),
        ]:
            column = f"{prefix}_{metric}"
            rows.extend(_correlation_rows(per_run, column=column, kind=kind, metric=metric, scope="overall"))
            for model, model_df in per_run.groupby("model"):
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
            "graph_kind": kind,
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


def _last_checkpoint_path(metrics_path: Path) -> Path:
    checkpoints = [
        json.loads(line).get("checkpoint_path")
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checkpoints = [value for value in checkpoints if value]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint path in {metrics_path}")
    return Path(checkpoints[-1])


def _top_correlation(correlations: pd.DataFrame, graph_kind: str) -> dict:
    if correlations.empty:
        return {}
    df = correlations[correlations["graph_kind"] == graph_kind]
    if df.empty:
        return {}
    return df.sort_values("spearman_abs", ascending=False).iloc[0].to_dict()


def _as_float(value) -> float:
    return float(value) if value is not None else np.nan


if __name__ == "__main__":
    main()
