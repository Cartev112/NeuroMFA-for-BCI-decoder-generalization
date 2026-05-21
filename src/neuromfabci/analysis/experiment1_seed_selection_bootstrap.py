from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from neuromfabci.utils import json_safe


DEFAULT_STRATEGIES = [
    "validation_epoch20_only",
    "lowest_validation_loss_epoch20",
    "validation_epoch20_plus_spectrum_width_change_1_20",
    "validation_epoch20_plus_mean_r2_early_slope_1_20",
    "mean_r2_early_slope_1_20_only",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap paired uncertainty for Experiment 1 seed-selection strategies.")
    parser.add_argument("experiment_root")
    parser.add_argument("--selection-csv", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--baseline", default="validation_epoch20_only")
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260520)
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    selection_csv = Path(args.selection_csv) if args.selection_csv else (
        experiment_root / "dynamics" / "experiment1_dynamics_seed_selection.csv"
    )
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "dynamics" / "seed_selection_bootstrap"
    output_dir.mkdir(parents=True, exist_ok=True)

    selection = pd.read_csv(selection_csv)
    strategies = [strategy for strategy in args.strategies if strategy in set(selection["strategy"])]
    if args.baseline not in strategies:
        strategies.insert(0, args.baseline)
    paired = selection[selection["strategy"].isin(strategies)].copy()
    wide = paired.pivot_table(
        index=["subject", "model"],
        columns="strategy",
        values="selected_test_balanced_accuracy",
        aggfunc="first",
    )
    wide = wide.dropna(subset=[args.baseline])
    wide.to_csv(output_dir / "experiment1_seed_selection_wide.csv")

    strategy_summary = summarize_strategies(wide, strategies)
    strategy_summary.to_csv(output_dir / "experiment1_seed_selection_strategy_summary.csv", index=False)

    bootstrap_samples, pairwise = bootstrap_pairwise(
        wide,
        baseline=args.baseline,
        strategies=strategies,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    bootstrap_samples.to_csv(output_dir / "experiment1_seed_selection_bootstrap_samples.csv", index=False)
    pairwise.to_csv(output_dir / "experiment1_seed_selection_bootstrap_pairwise.csv", index=False)

    report = {
        "experiment_root": str(experiment_root),
        "selection_csv": str(selection_csv),
        "baseline": args.baseline,
        "strategies": strategies,
        "n_groups": int(len(wide)),
        "n_bootstrap": int(args.n_bootstrap),
        "strategy_summary": strategy_summary.to_dict(orient="records"),
        "pairwise_vs_baseline": pairwise.to_dict(orient="records"),
    }
    (output_dir / "experiment1_seed_selection_bootstrap_report.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def summarize_strategies(wide: pd.DataFrame, strategies: list[str]) -> pd.DataFrame:
    rows = []
    for strategy in strategies:
        if strategy not in wide:
            continue
        values = pd.to_numeric(wide[strategy], errors="coerce").dropna()
        rows.append(
            {
                "strategy": strategy,
                "groups": int(len(values)),
                "mean_selected_test_balanced_accuracy": float(values.mean()),
                "std_selected_test_balanced_accuracy": float(values.std(ddof=1)),
                "sem_selected_test_balanced_accuracy": float(values.std(ddof=1) / np.sqrt(len(values))),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_selected_test_balanced_accuracy", ascending=False)


def bootstrap_pairwise(
    wide: pd.DataFrame,
    *,
    baseline: str,
    strategies: list[str],
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = len(wide)
    bootstrap_rows = []
    for draw_idx in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        sample = wide.iloc[sample_idx]
        row = {"bootstrap_idx": draw_idx}
        for strategy in strategies:
            if strategy in sample:
                row[strategy] = float(sample[strategy].mean())
        bootstrap_rows.append(row)
    bootstrap = pd.DataFrame(bootstrap_rows)

    pair_rows = []
    for strategy in strategies:
        if strategy == baseline or strategy not in wide:
            continue
        observed_diff = float((wide[strategy] - wide[baseline]).mean())
        diffs = bootstrap[strategy] - bootstrap[baseline]
        group_diffs = wide[strategy] - wide[baseline]
        pair_rows.append(
            {
                "strategy": strategy,
                "baseline": baseline,
                "groups": int(group_diffs.notna().sum()),
                "observed_mean_difference": observed_diff,
                "observed_median_group_difference": float(group_diffs.median()),
                "fraction_groups_above_baseline": float((group_diffs > 0).mean()),
                "bootstrap_ci_low": float(np.quantile(diffs, 0.025)),
                "bootstrap_ci_high": float(np.quantile(diffs, 0.975)),
                "bootstrap_probability_above_baseline": float((diffs > 0).mean()),
            }
        )
    return bootstrap, pd.DataFrame(pair_rows).sort_values("observed_mean_difference", ascending=False)


if __name__ == "__main__":
    main()
