from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch import nn

from neuromfabci.graphs import build_weight_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.utils import json_safe


METRICS = ["spectrum_width", "alpha_peak", "mean_r2"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run shuffled-weight NeuroMFA controls for Experiment 1 checkpoints.")
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--n-shuffles", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "controls" / "shuffled_weights"
    output_dir.mkdir(parents=True, exist_ok=True)

    final_df = load_final_summary(experiment_root / "summary.jsonl")
    samples = compute_shuffled_controls(
        final_df,
        n_shuffles=args.n_shuffles,
        seed=args.seed,
        device=args.device,
        sample_jsonl=output_dir / "experiment1_shuffled_weight_samples.jsonl",
    )
    samples.to_csv(output_dir / "experiment1_shuffled_weight_samples.csv", index=False)

    features = summarize_shuffles(final_df, samples)
    features.to_csv(output_dir / "experiment1_shuffled_weight_features.csv", index=False)

    by_model = summarize_by_model(features)
    by_model.to_csv(output_dir / "experiment1_shuffled_weight_by_model.csv", index=False)

    correlations = compute_correlations(features)
    correlations.to_csv(output_dir / "experiment1_shuffled_weight_correlations.csv", index=False)

    report = {
        "n_runs": int(len(final_df)),
        "n_shuffle_samples": int(len(samples)),
        "n_shuffles_per_run": int(args.n_shuffles),
        "subjects": sorted(int(value) for value in final_df["subject"].unique().tolist()),
        "models": sorted(str(value) for value in final_df["model"].unique().tolist()),
        "seeds": sorted(int(value) for value in final_df["seed"].unique().tolist()),
        "by_model": by_model.to_dict(orient="records"),
        "top_real_correlation": _top_correlation(correlations, "real"),
        "top_shuffled_correlation": _top_correlation(correlations, "shuffled_mean"),
    }
    (output_dir / "experiment1_shuffled_weight_summary.json").write_text(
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
                "real_spectrum_width": weight.get("spectrum_width"),
                "real_alpha_peak": weight.get("alpha_peak"),
                "real_mean_r2": weight.get("mean_r2"),
                "run_dir": record["run_dir"],
            }
        )
    return pd.DataFrame(rows)


def compute_shuffled_controls(
    final_df: pd.DataFrame,
    *,
    n_shuffles: int,
    seed: int,
    device: str,
    sample_jsonl: Path,
) -> pd.DataFrame:
    completed = _completed_sample_keys(sample_jsonl)
    for run_idx, record in enumerate(final_df.to_dict(orient="records")):
        checkpoint_path = _checkpoint_path(record)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        for shuffle_idx in range(n_shuffles):
            key = (int(record["subject"]), str(record["model"]), int(record["seed"]), int(shuffle_idx))
            if key in completed:
                continue
            model = build_model(
                ModelConfig(
                    name=record["model"],
                    n_channels=int(record["n_channels"]),
                    n_outputs=int(record["n_outputs"]),
                    n_times=int(record["n_times"]),
                )
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            shuffle_supported_weights(model, seed=seed + run_idx * 1000 + shuffle_idx)
            graph = build_weight_nin(model.cpu(), include_inputs=True)
            metrics = compute_neuromfa_metrics(graph, symmetrize=True).to_dict()
            row = {
                "subject": int(record["subject"]),
                "model": str(record["model"]),
                "seed": int(record["seed"]),
                "shuffle_idx": int(shuffle_idx),
                "checkpoint_path": str(checkpoint_path),
                "spectrum_width": metrics.get("spectrum_width"),
                "alpha_peak": metrics.get("alpha_peak"),
                "mean_r2": metrics.get("mean_r2"),
            }
            _append_jsonl(sample_jsonl, row)
            completed.add(key)
            if len(completed) % 25 == 0:
                print(f"Completed shuffled-weight samples: {len(completed)}", flush=True)
    return _load_sample_jsonl(sample_jsonl)


def shuffle_supported_weights(model: nn.Module, *, seed: int) -> None:
    """Shuffle Conv/Linear weight values within each layer while preserving distributions."""

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    with torch.no_grad():
        for module in model.modules():
            if not isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                continue
            weight = module.weight.detach().cpu()
            flat = weight.flatten()
            if flat.numel() <= 1:
                continue
            permutation = torch.randperm(flat.numel(), generator=generator)
            shuffled = flat[permutation].reshape_as(weight).to(module.weight.device)
            module.weight.copy_(shuffled)


def summarize_shuffles(final_df: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    grouped = samples.groupby(["subject", "model", "seed"], as_index=False)
    summary = grouped.agg(
        shuffled_spectrum_width_mean=("spectrum_width", "mean"),
        shuffled_spectrum_width_std=("spectrum_width", "std"),
        shuffled_alpha_peak_mean=("alpha_peak", "mean"),
        shuffled_alpha_peak_std=("alpha_peak", "std"),
        shuffled_mean_r2_mean=("mean_r2", "mean"),
        shuffled_mean_r2_std=("mean_r2", "std"),
    )
    merged = final_df.merge(summary, on=["subject", "model", "seed"], how="left")
    for metric in METRICS:
        real = f"real_{metric}"
        mean = f"shuffled_{metric}_mean"
        std = f"shuffled_{metric}_std"
        merged[f"{metric}_real_minus_shuffled_mean"] = merged[real] - merged[mean]
        merged[f"{metric}_real_vs_shuffle_z"] = (merged[real] - merged[mean]) / merged[std].replace(0, np.nan)
    return merged


def summarize_by_model(features: pd.DataFrame) -> pd.DataFrame:
    aggregations = {
        "runs": ("test_balanced_accuracy", "count"),
        "mean_test_balanced_accuracy": ("test_balanced_accuracy", "mean"),
    }
    for metric in METRICS:
        aggregations[f"mean_real_{metric}"] = (f"real_{metric}", "mean")
        aggregations[f"mean_shuffled_{metric}"] = (f"shuffled_{metric}_mean", "mean")
        aggregations[f"mean_{metric}_real_minus_shuffled"] = (f"{metric}_real_minus_shuffled_mean", "mean")
        aggregations[f"mean_{metric}_real_vs_shuffle_z"] = (f"{metric}_real_vs_shuffle_z", "mean")
    return features.groupby("model", as_index=False).agg(**aggregations).sort_values("model")


def compute_correlations(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    predictor_columns = []
    for metric in METRICS:
        predictor_columns.append((f"real_{metric}", "real", metric))
        predictor_columns.append((f"shuffled_{metric}_mean", "shuffled_mean", metric))
        predictor_columns.append((f"{metric}_real_minus_shuffled_mean", "real_minus_shuffled", metric))
        predictor_columns.append((f"{metric}_real_vs_shuffle_z", "real_vs_shuffle_z", metric))
    for column, predictor_kind, metric in predictor_columns:
        rows.extend(_correlation_rows(features, column, predictor_kind, metric, scope="overall"))
        for model, model_df in features.groupby("model"):
            rows.extend(_correlation_rows(model_df, column, predictor_kind, metric, scope=f"model:{model}"))
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    return result.sort_values("spearman_abs", ascending=False)


def _correlation_rows(
    df: pd.DataFrame,
    column: str,
    predictor_kind: str,
    metric: str,
    *,
    scope: str,
) -> list[dict]:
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
            "predictor_kind": predictor_kind,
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


def _checkpoint_path(record: dict) -> Path:
    path = Path(record["run_dir"]) / "checkpoints" / f"epoch_{int(record['epochs']):03d}.pt"
    if path.exists():
        return path
    metrics_path = Path(record["run_dir"]) / "metrics.jsonl"
    checkpoints = [
        json.loads(line).get("checkpoint_path")
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    checkpoints = [value for value in checkpoints if value]
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found for run: {record['run_dir']}")
    return Path(checkpoints[-1])


def _completed_sample_keys(path: Path) -> set[tuple[int, str, int, int]]:
    if not path.exists():
        return set()
    return {
        (int(row["subject"]), str(row["model"]), int(row["seed"]), int(row["shuffle_idx"]))
        for row in _read_jsonl(path)
    }


def _load_sample_jsonl(path: Path) -> pd.DataFrame:
    rows = _read_jsonl(path)
    if not rows:
        return pd.DataFrame(columns=["subject", "model", "seed", "shuffle_idx", "checkpoint_path", *METRICS])
    return pd.DataFrame(rows)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(json_safe(row), allow_nan=False, sort_keys=True) + "\n")


def _top_correlation(correlations: pd.DataFrame, predictor_kind: str) -> dict:
    if correlations.empty:
        return {}
    df = correlations[correlations["predictor_kind"] == predictor_kind]
    if df.empty:
        return {}
    return df.sort_values("spearman_abs", ascending=False).iloc[0].to_dict()


if __name__ == "__main__":
    main()
