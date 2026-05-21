from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from neuromfabci.utils import json_safe


STRUCTURAL_FEATURES = [
    "spectrum_width_final",
    "alpha_peak_final",
    "mean_r2_final",
    "spectrum_width_change_1_20",
    "alpha_peak_change_1_20",
    "mean_r2_early_slope_1_20",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze validation-accuracy-matched Experiment 1 run pairs.")
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--tolerances", type=float, nargs="+", default=[0.005, 0.01, 0.02])
    parser.add_argument("--match-scope", choices=["subject_model", "model", "all"], default="subject_model")
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "validation_matched_pairs"
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = pd.read_csv(experiment_root / "dynamics" / "experiment1_dynamics_features.csv")
    pairs = build_matched_pairs(runs, tolerances=args.tolerances, match_scope=args.match_scope)
    pairs.to_csv(output_dir / "experiment1_validation_matched_pairs.csv", index=False)

    summary = summarize_pairs(pairs)
    summary.to_csv(output_dir / "experiment1_validation_matched_pair_summary.csv", index=False)

    report = {
        "experiment_root": str(experiment_root),
        "match_scope": args.match_scope,
        "tolerances": [float(value) for value in args.tolerances],
        "n_pairs": int(len(pairs)),
        "summary": summary.to_dict(orient="records"),
        "top_result": _top_result(summary),
    }
    (output_dir / "experiment1_validation_matched_pair_report.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def build_matched_pairs(
    runs: pd.DataFrame,
    *,
    tolerances: Iterable[float],
    match_scope: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    runs = runs.copy()
    runs["_all"] = "all"
    group_cols = _group_columns(match_scope)
    for tolerance in tolerances:
        for keys, group in runs.groupby(group_cols, dropna=False):
            group = group.reset_index(drop=True).copy()
            for left_idx in range(len(group)):
                for right_idx in range(left_idx + 1, len(group)):
                    left = group.iloc[left_idx]
                    right = group.iloc[right_idx]
                    validation_gap = abs(
                        float(left["validation_balanced_accuracy"]) - float(right["validation_balanced_accuracy"])
                    )
                    if validation_gap > tolerance:
                        continue
                    if float(left["test_balanced_accuracy"]) == float(right["test_balanced_accuracy"]):
                        continue
                    row = {
                        "tolerance": float(tolerance),
                        "match_scope": match_scope,
                        "validation_gap_abs": validation_gap,
                        "test_gap_abs": abs(float(left["test_balanced_accuracy"]) - float(right["test_balanced_accuracy"])),
                        "better_subject": int(left["subject"] if left["test_balanced_accuracy"] > right["test_balanced_accuracy"] else right["subject"]),
                        "worse_subject": int(right["subject"] if left["test_balanced_accuracy"] > right["test_balanced_accuracy"] else left["subject"]),
                        "better_model": str(left["model"] if left["test_balanced_accuracy"] > right["test_balanced_accuracy"] else right["model"]),
                        "worse_model": str(right["model"] if left["test_balanced_accuracy"] > right["test_balanced_accuracy"] else left["model"]),
                        "better_seed": int(left["seed"] if left["test_balanced_accuracy"] > right["test_balanced_accuracy"] else right["seed"]),
                        "worse_seed": int(right["seed"] if left["test_balanced_accuracy"] > right["test_balanced_accuracy"] else left["seed"]),
                    }
                    better, worse = (left, right) if left["test_balanced_accuracy"] > right["test_balanced_accuracy"] else (right, left)
                    for feature in STRUCTURAL_FEATURES:
                        if feature not in group:
                            continue
                        row[f"{feature}_better_minus_worse"] = float(better[feature]) - float(worse[feature])
                    rows.append(row)
    return pd.DataFrame(rows)


def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if pairs.empty:
        return pd.DataFrame(
            columns=[
                "tolerance",
                "feature",
                "n_pairs",
                "mean_better_minus_worse",
                "median_better_minus_worse",
                "fraction_better_higher",
                "spearman_r_with_test_gap",
                "spearman_p",
                "pearson_r_with_test_gap",
                "pearson_p",
            ]
        )
    for tolerance, tol_df in pairs.groupby("tolerance"):
        for feature in STRUCTURAL_FEATURES:
            column = f"{feature}_better_minus_worse"
            if column not in tol_df:
                continue
            diff = pd.to_numeric(tol_df[column], errors="coerce")
            test_gap = pd.to_numeric(tol_df["test_gap_abs"], errors="coerce")
            valid = diff.notna() & test_gap.notna()
            if valid.sum() < 3 or diff[valid].nunique() < 2:
                spearman = (np.nan, np.nan)
                pearson = (np.nan, np.nan)
            else:
                spearman_result = spearmanr(diff[valid], test_gap[valid])
                pearson_result = pearsonr(diff[valid], test_gap[valid])
                spearman = (float(spearman_result.statistic), float(spearman_result.pvalue))
                pearson = (float(pearson_result.statistic), float(pearson_result.pvalue))
            rows.append(
                {
                    "tolerance": float(tolerance),
                    "feature": feature,
                    "n_pairs": int(valid.sum()),
                    "mean_better_minus_worse": float(diff[valid].mean()) if valid.any() else np.nan,
                    "median_better_minus_worse": float(diff[valid].median()) if valid.any() else np.nan,
                    "fraction_better_higher": float((diff[valid] > 0).mean()) if valid.any() else np.nan,
                    "spearman_r_with_test_gap": spearman[0],
                    "spearman_p": spearman[1],
                    "pearson_r_with_test_gap": pearson[0],
                    "pearson_p": pearson[1],
                }
            )
    return pd.DataFrame(rows).sort_values(["tolerance", "spearman_p", "feature"], na_position="last")


def _group_columns(match_scope: str) -> list[str]:
    if match_scope == "subject_model":
        return ["subject", "model"]
    if match_scope == "model":
        return ["model"]
    return ["_all"]


def _top_result(summary: pd.DataFrame) -> dict:
    if summary.empty:
        return {}
    valid = summary.dropna(subset=["spearman_p"]).copy()
    if valid.empty:
        return {}
    return valid.sort_values("spearman_p").iloc[0].to_dict()


if __name__ == "__main__":
    main()
