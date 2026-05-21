from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler

from neuromfabci.data.bnci import build_bnci_cross_session_loaders
from neuromfabci.graphs import build_activation_nin
from neuromfabci.models.build_model import ModelConfig, build_model
from neuromfabci.neuromfa import compute_neuromfa_metrics
from neuromfabci.utils import json_safe


METRICS = ["spectrum_width", "alpha_peak", "mean_r2", "asymmetry"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare final weight and activation NeuroMFA for Experiment 1.")
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--checkpoint-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--activation-max-batches", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "activation_comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    final_records = _load_final_records(experiment_root / "summary.jsonl")
    final_records = _filter_records(final_records, subjects=args.subjects, models=args.models, seeds=args.seeds)

    rows = []
    loaders_by_subject: dict[int, Any] = {}
    for record in final_records:
        subject = int(record["subject"])
        if subject not in loaders_by_subject:
            loaders_by_subject[subject] = build_bnci_cross_session_loaders(
                subject_id=subject,
                batch_size=args.batch_size,
                seed=args.split_seed,
            )

        run_output = (
            output_dir
            / f"subject_{subject:02d}"
            / str(record["model"])
            / f"seed_{int(record['seed']):02d}"
            / "activation_summary.json"
        )
        if args.skip_existing and run_output.exists():
            payload = json.loads(run_output.read_text(encoding="utf-8"))
        else:
            payload = _compute_one(
                record,
                loaders_by_subject[subject],
                checkpoint_epoch=args.checkpoint_epoch,
                max_batches=args.activation_max_batches,
                device=args.device,
            )
            run_output.parent.mkdir(parents=True, exist_ok=True)
            run_output.write_text(
                json.dumps(json_safe(payload), allow_nan=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        rows.append(_flatten_payload(payload))
        print(json.dumps(_short_status(payload), allow_nan=False, sort_keys=True))

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "experiment1_activation_weight_comparison.csv", index=False)
    _write_jsonl(output_dir / "experiment1_activation_weight_comparison.jsonl", rows)

    correlations = _compute_correlations(comparison)
    correlations.to_csv(output_dir / "experiment1_activation_correlations.csv", index=False)

    partial = _compute_partial_regressions(comparison)
    partial.to_csv(output_dir / "experiment1_activation_partial_regressions.csv", index=False)

    paired = _summarize_paired_metrics(comparison)
    paired.to_csv(output_dir / "experiment1_activation_paired_metric_summary.csv", index=False)

    report = {
        "n_runs": int(len(comparison)),
        "activation_max_batches": int(args.activation_max_batches),
        "top_correlation": _top_correlation(correlations),
        "top_partial": _top_partial(partial),
        "paired_metric_summary": paired.to_dict(orient="records"),
    }
    (output_dir / "experiment1_activation_comparison_summary.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def _load_final_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _filter_records(
    records: list[dict[str, Any]],
    *,
    subjects: list[int] | None,
    models: list[str] | None,
    seeds: list[int] | None,
) -> list[dict[str, Any]]:
    subject_set = set(subjects) if subjects is not None else None
    model_set = {model.lower() for model in models} if models is not None else None
    seed_set = set(seeds) if seeds is not None else None
    filtered = []
    for record in records:
        if subject_set is not None and int(record["subject"]) not in subject_set:
            continue
        if model_set is not None and str(record["model"]).lower() not in model_set:
            continue
        if seed_set is not None and int(record["seed"]) not in seed_set:
            continue
        filtered.append(record)
    return filtered


def _compute_one(
    record: dict[str, Any],
    loaders,
    *,
    checkpoint_epoch: int | None,
    max_batches: int,
    device: str,
) -> dict[str, Any]:
    epoch = int(checkpoint_epoch or record["epochs"])
    checkpoint_path = Path(record["run_dir"]) / "checkpoints" / f"epoch_{epoch:03d}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    model = build_model(
        ModelConfig(
            name=record["model"],
            n_channels=loaders.n_channels,
            n_outputs=loaders.n_outputs,
            n_times=loaders.n_times,
        )
    )
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    graph = build_activation_nin(
        model,
        loaders.validation_loader,
        max_batches=max_batches,
        device=device,
    )
    activation_metrics = compute_neuromfa_metrics(graph, symmetrize=True).to_dict()

    return {
        "experiment": "experiment1_activation_comparison",
        "subject": int(record["subject"]),
        "model": record["model"],
        "seed": int(record["seed"]),
        "checkpoint_epoch": epoch,
        "activation_max_batches": max_batches,
        "validation_balanced_accuracy": record["final_validation"]["balanced_accuracy"],
        "validation_loss": record["final_validation"]["loss"],
        "test_balanced_accuracy": record["test"]["balanced_accuracy"],
        "test_macro_f1": record["test"]["macro_f1"],
        "test_cohen_kappa": record["test"]["cohen_kappa"],
        "generalization_gap_balanced_accuracy": record["generalization_gap_balanced_accuracy"],
        "weight_neuromfa": record["last_weight_neuromfa"],
        "activation_neuromfa": activation_metrics,
        "checkpoint_path": str(checkpoint_path),
        "run_dir": record["run_dir"],
    }


def _flatten_payload(payload: dict[str, Any]) -> dict[str, Any]:
    row = {
        "subject": payload["subject"],
        "model": payload["model"],
        "seed": payload["seed"],
        "checkpoint_epoch": payload["checkpoint_epoch"],
        "activation_max_batches": payload["activation_max_batches"],
        "validation_balanced_accuracy": payload["validation_balanced_accuracy"],
        "validation_loss": payload["validation_loss"],
        "test_balanced_accuracy": payload["test_balanced_accuracy"],
        "test_macro_f1": payload["test_macro_f1"],
        "test_cohen_kappa": payload["test_cohen_kappa"],
        "generalization_gap_balanced_accuracy": payload["generalization_gap_balanced_accuracy"],
        "run_dir": payload["run_dir"],
    }
    for source in ["weight", "activation"]:
        metrics = payload[f"{source}_neuromfa"] or {}
        for metric in METRICS + ["n_nodes", "n_edges"]:
            row[f"{source}_{metric}"] = metrics.get(metric)
    for metric in METRICS:
        activation_value = row[f"activation_{metric}"]
        weight_value = row[f"weight_{metric}"]
        if activation_value is None or weight_value is None:
            row[f"activation_minus_weight_{metric}"] = np.nan
        else:
            row[f"activation_minus_weight_{metric}"] = activation_value - weight_value
    return row


def _compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    features = _feature_names(df)
    for feature in features:
        rows.extend(_correlation_rows(df, feature, scope="overall"))
        for model, model_df in df.groupby("model"):
            rows.extend(_correlation_rows(model_df, feature, scope=f"model:{model}"))
    if not rows:
        return pd.DataFrame(
            columns=["scope", "feature", "n", "pearson_r", "pearson_p", "spearman_r", "spearman_p", "spearman_abs"]
        )
    return pd.DataFrame(rows).sort_values("spearman_abs", ascending=False)


def _correlation_rows(df: pd.DataFrame, feature: str, *, scope: str) -> list[dict[str, Any]]:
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


def _compute_partial_regressions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in _feature_names(df):
        work = df[["test_balanced_accuracy", "validation_balanced_accuracy", "subject", "model", "seed", feature]].copy()
        work[feature] = pd.to_numeric(work[feature], errors="coerce")
        work = work.dropna()
        if len(work) < 30 or work[feature].nunique() < 2:
            continue
        work["z_feature"] = StandardScaler().fit_transform(work[[feature]])
        formula = "test_balanced_accuracy ~ validation_balanced_accuracy + z_feature + C(model) + C(subject) + C(seed)"
        fit = smf.ols(formula, data=work).fit(cov_type="HC3")
        rows.append(
            {
                "feature": feature,
                "n": int(len(work)),
                "coef": float(fit.params.get("z_feature", np.nan)),
                "p_value": float(fit.pvalues.get("z_feature", np.nan)),
                "r_squared": float(fit.rsquared),
                "adj_r_squared": float(fit.rsquared_adj),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["feature", "n", "coef", "p_value", "r_squared", "adj_r_squared"])
    return pd.DataFrame(rows).sort_values("p_value")


def _summarize_paired_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        weight = pd.to_numeric(df[f"weight_{metric}"], errors="coerce")
        activation = pd.to_numeric(df[f"activation_{metric}"], errors="coerce")
        valid = weight.notna() & activation.notna()
        rows.append(
            {
                "metric": metric,
                "n": int(valid.sum()),
                "weight_mean": float(weight[valid].mean()),
                "activation_mean": float(activation[valid].mean()),
                "activation_minus_weight_mean": float((activation[valid] - weight[valid]).mean()),
                "weight_std": float(weight[valid].std(ddof=1)),
                "activation_std": float(activation[valid].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def _feature_names(df: pd.DataFrame) -> list[str]:
    names = []
    for prefix in ["weight", "activation", "activation_minus_weight"]:
        for metric in METRICS:
            name = f"{prefix}_{metric}"
            if name in df.columns:
                names.append(name)
    return names


def _top_correlation(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {}
    return df.sort_values("spearman_abs", ascending=False).iloc[0].to_dict()


def _top_partial(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {}
    return df.sort_values("p_value").iloc[0].to_dict()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(json_safe(row), allow_nan=False, sort_keys=True) + "\n")


def _short_status(payload: dict[str, Any]) -> dict[str, Any]:
    activation = payload["activation_neuromfa"]
    return {
        "subject": payload["subject"],
        "model": payload["model"],
        "seed": payload["seed"],
        "test_balanced_accuracy": payload["test_balanced_accuracy"],
        "activation_spectrum_width": activation["spectrum_width"],
        "activation_alpha_peak": activation["alpha_peak"],
        "activation_mean_r2": activation["mean_r2"],
    }


if __name__ == "__main__":
    main()
