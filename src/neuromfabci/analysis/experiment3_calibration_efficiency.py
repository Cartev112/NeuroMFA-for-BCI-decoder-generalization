from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr, spearmanr
from sklearn.preprocessing import StandardScaler

from neuromfabci.utils import json_safe


SOURCE_NEUROMFA_PREDICTORS = [
    "source_spectrum_width",
    "source_alpha_peak",
    "source_mean_r2",
]

BASELINE_PREDICTORS = [
    "source_validation_balanced_accuracy",
    "zero_shot_target_balanced_accuracy",
]

EFFICIENCY_OUTCOMES = [
    "gain_at_005",
    "gain_at_010",
    "gain_at_025",
    "gain_at_050",
    "full_calibration_gain",
    "best_gain",
    "auc_gain",
    "auc_target_balanced_accuracy",
    "n_calibration_to_90pct_full_gain",
    "n_calibration_to_ba_0_50",
    "n_calibration_to_ba_0_60",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze whether source NeuroMFA metrics predict Experiment 3 calibration efficiency."
    )
    parser.add_argument("experiment_root")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    experiment_root = Path(args.experiment_root)
    output_dir = Path(args.output_dir) if args.output_dir else experiment_root / "calibration_efficiency"
    output_dir.mkdir(parents=True, exist_ok=True)

    per_run = load_per_run(experiment_root)
    efficiency = build_efficiency_table(per_run)
    efficiency.to_csv(output_dir / "experiment3_calibration_efficiency_features.csv", index=False)

    correlations = compute_correlations(efficiency)
    correlations.to_csv(output_dir / "experiment3_calibration_efficiency_correlations.csv", index=False)

    partial = compute_partial_regressions(efficiency)
    partial.to_csv(output_dir / "experiment3_calibration_efficiency_partial_regressions.csv", index=False)

    report = {
        "n_calibration_curves": int(len(efficiency)),
        "held_out_subjects": sorted(int(value) for value in efficiency["held_out_subject"].unique().tolist()),
        "models": sorted(str(value) for value in efficiency["model"].unique().tolist()),
        "seeds": sorted(int(value) for value in efficiency["seed"].unique().tolist()),
        "source_neuromfa_predictors": SOURCE_NEUROMFA_PREDICTORS,
        "baseline_predictors": BASELINE_PREDICTORS,
        "efficiency_outcomes": EFFICIENCY_OUTCOMES,
        "top_source_neuromfa_correlation": _top_correlation(correlations, source_only=True),
        "top_baseline_correlation": _top_correlation(correlations, source_only=False, baseline_only=True),
        "top_source_neuromfa_partial_without_subject_fe": _top_partial(
            partial,
            control_set="baseline_no_subject_fe",
        ),
        "top_source_neuromfa_partial_with_subject_fe": _top_partial(
            partial,
            control_set="strict_with_subject_fe",
        ),
    }
    (output_dir / "experiment3_calibration_efficiency_summary.json").write_text(
        json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(json_safe(report), allow_nan=False, indent=2, sort_keys=True))


def load_per_run(experiment_root: Path) -> pd.DataFrame:
    table_path = experiment_root / "tables" / "experiment3_calibration_per_run.csv"
    if table_path.exists():
        return pd.read_csv(table_path)

    records = [
        json.loads(line)
        for line in (experiment_root / "summary.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = []
    for record in records:
        source_neuromfa = record.get("source_weight_neuromfa") or {}
        final_neuromfa = record.get("final_weight_neuromfa") or {}
        rows.append(
            {
                "held_out_subject": record["held_out_subject"],
                "model": record["model"],
                "seed": record["seed"],
                "calibration_fraction": record["calibration_fraction"],
                "n_calibration": record["metadata"]["n_calibration"],
                "source_validation_balanced_accuracy": record["source_validation"]["balanced_accuracy"],
                "zero_shot_target_balanced_accuracy": record["zero_shot_target_test"]["balanced_accuracy"],
                "target_test_balanced_accuracy": record["target_test"]["balanced_accuracy"],
                "target_test_gain_over_zero_shot": record["target_test_gain_over_zero_shot"],
                "source_spectrum_width": source_neuromfa.get("spectrum_width"),
                "source_alpha_peak": source_neuromfa.get("alpha_peak"),
                "source_mean_r2": source_neuromfa.get("mean_r2"),
                "final_spectrum_width": final_neuromfa.get("spectrum_width"),
                "final_alpha_peak": final_neuromfa.get("alpha_peak"),
                "final_mean_r2": final_neuromfa.get("mean_r2"),
                "run_dir": record["run_dir"],
            }
        )
    return pd.DataFrame(rows)


def build_efficiency_table(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    expected_fractions = {0.0, 0.05, 0.1, 0.25, 0.5, 1.0}
    for (subject, model, seed), group in per_run.groupby(["held_out_subject", "model", "seed"]):
        group = group.copy().sort_values("calibration_fraction")
        fractions = set(float(value) for value in group["calibration_fraction"].tolist())
        if not expected_fractions.issubset(fractions):
            missing = sorted(expected_fractions - fractions)
            raise ValueError(f"Missing calibration fractions for subject={subject}, model={model}, seed={seed}: {missing}")

        by_fraction = {
            float(row["calibration_fraction"]): row
            for row in group.to_dict(orient="records")
        }
        zero_row = by_fraction[0.0]
        zero_shot = float(zero_row["zero_shot_target_balanced_accuracy"])
        ordered = group.sort_values("calibration_fraction")
        frac_values = ordered["calibration_fraction"].to_numpy(dtype=float)
        ba_values = ordered["target_test_balanced_accuracy"].to_numpy(dtype=float)
        gain_values = ba_values - zero_shot

        row = {
            "held_out_subject": int(subject),
            "model": model,
            "seed": int(seed),
            "source_validation_balanced_accuracy": _float_or_nan(zero_row["source_validation_balanced_accuracy"]),
            "zero_shot_target_balanced_accuracy": zero_shot,
            "source_spectrum_width": _float_or_nan(zero_row["source_spectrum_width"]),
            "source_alpha_peak": _float_or_nan(zero_row["source_alpha_peak"]),
            "source_mean_r2": _float_or_nan(zero_row["source_mean_r2"]),
            "zero_shot_ba": zero_shot,
            "full_calibration_ba": float(by_fraction[1.0]["target_test_balanced_accuracy"]),
            "full_calibration_gain": float(by_fraction[1.0]["target_test_balanced_accuracy"]) - zero_shot,
            "best_ba": float(np.nanmax(ba_values)),
            "best_gain": float(np.nanmax(gain_values)),
            "auc_target_balanced_accuracy": float(np.trapezoid(ba_values, frac_values)),
            "auc_gain": float(np.trapezoid(gain_values, frac_values)),
        }

        for fraction in [0.05, 0.1, 0.25, 0.5, 1.0]:
            suffix = _fraction_suffix(fraction)
            ba = float(by_fraction[fraction]["target_test_balanced_accuracy"])
            row[f"ba_at_{suffix}"] = ba
            row[f"gain_at_{suffix}"] = ba - zero_shot
            row[f"n_calibration_at_{suffix}"] = int(by_fraction[fraction]["n_calibration"])

        row["n_calibration_to_90pct_full_gain"] = _n_to_relative_gain(group, zero_shot, row["full_calibration_gain"], 0.90)
        row["fraction_to_90pct_full_gain"] = _fraction_to_relative_gain(group, zero_shot, row["full_calibration_gain"], 0.90)
        row["n_calibration_to_ba_0_50"] = _n_to_ba(group, 0.50)
        row["fraction_to_ba_0_50"] = _fraction_to_ba(group, 0.50)
        row["n_calibration_to_ba_0_60"] = _n_to_ba(group, 0.60)
        row["fraction_to_ba_0_60"] = _fraction_to_ba(group, 0.60)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["held_out_subject", "model", "seed"])


def compute_correlations(efficiency: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in EFFICIENCY_OUTCOMES:
        for predictor in SOURCE_NEUROMFA_PREDICTORS + BASELINE_PREDICTORS:
            rows.extend(_correlation_rows(efficiency, predictor, outcome, scope="overall"))
            for model, model_df in efficiency.groupby("model"):
                rows.extend(_correlation_rows(model_df, predictor, outcome, scope=f"model:{model}"))
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["spearman_p_bh"] = _bh_adjust(result["spearman_p"].to_numpy(dtype=float))
    result["pearson_p_bh"] = _bh_adjust(result["pearson_p"].to_numpy(dtype=float))
    return result.sort_values(["predictor_kind", "spearman_abs"], ascending=[False, False])


def _correlation_rows(df: pd.DataFrame, predictor: str, outcome: str, *, scope: str) -> list[dict]:
    x = pd.to_numeric(df[predictor], errors="coerce")
    y = pd.to_numeric(df[outcome], errors="coerce")
    valid = x.notna() & y.notna()
    if valid.sum() < 6 or x[valid].nunique() < 2 or y[valid].nunique() < 2:
        return []
    pearson = pearsonr(x[valid], y[valid])
    spearman = spearmanr(x[valid], y[valid])
    return [
        {
            "scope": scope,
            "predictor": predictor,
            "predictor_kind": "source_neuromfa" if predictor in SOURCE_NEUROMFA_PREDICTORS else "baseline",
            "outcome": outcome,
            "n": int(valid.sum()),
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
            "spearman_r": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
            "spearman_abs": abs(float(spearman.statistic)),
        }
    ]


def compute_partial_regressions(efficiency: pd.DataFrame) -> pd.DataFrame:
    rows = []
    control_sets = {
        "baseline_no_subject_fe": "source_validation_balanced_accuracy + zero_shot_target_balanced_accuracy + C(model) + C(seed)",
        "strict_with_subject_fe": (
            "source_validation_balanced_accuracy + zero_shot_target_balanced_accuracy "
            "+ C(model) + C(seed) + C(held_out_subject)"
        ),
    }
    for outcome in EFFICIENCY_OUTCOMES:
        for predictor in SOURCE_NEUROMFA_PREDICTORS:
            for control_set, controls in control_sets.items():
                cols = [
                    outcome,
                    predictor,
                    "source_validation_balanced_accuracy",
                    "zero_shot_target_balanced_accuracy",
                    "model",
                    "seed",
                    "held_out_subject",
                ]
                df = efficiency[cols].copy()
                df[outcome] = pd.to_numeric(df[outcome], errors="coerce")
                df[predictor] = pd.to_numeric(df[predictor], errors="coerce")
                df = df.dropna()
                if len(df) < 30 or df[predictor].nunique() < 2 or df[outcome].nunique() < 2:
                    continue
                df["z_predictor"] = StandardScaler().fit_transform(df[[predictor]])
                formula = f"{outcome} ~ z_predictor + {controls}"
                fit = smf.ols(formula, data=df).fit(cov_type="HC3")
                rows.append(
                    {
                        "control_set": control_set,
                        "predictor": predictor,
                        "outcome": outcome,
                        "n": int(len(df)),
                        "coef": float(fit.params.get("z_predictor", np.nan)),
                        "p_value": float(fit.pvalues.get("z_predictor", np.nan)),
                        "r_squared": float(fit.rsquared),
                        "adj_r_squared": float(fit.rsquared_adj),
                        "source_validation_coef": float(fit.params.get("source_validation_balanced_accuracy", np.nan)),
                        "source_validation_p_value": float(fit.pvalues.get("source_validation_balanced_accuracy", np.nan)),
                        "zero_shot_coef": float(fit.params.get("zero_shot_target_balanced_accuracy", np.nan)),
                        "zero_shot_p_value": float(fit.pvalues.get("zero_shot_target_balanced_accuracy", np.nan)),
                    }
                )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["p_value_bh"] = _bh_adjust(result["p_value"].to_numpy(dtype=float))
    return result.sort_values("p_value")


def _n_to_relative_gain(group: pd.DataFrame, zero_shot: float, full_gain: float, fraction: float) -> float:
    if not np.isfinite(full_gain) or full_gain <= 0:
        return np.nan
    threshold = zero_shot + fraction * full_gain
    return _n_to_ba(group, threshold)


def _fraction_to_relative_gain(group: pd.DataFrame, zero_shot: float, full_gain: float, fraction: float) -> float:
    if not np.isfinite(full_gain) or full_gain <= 0:
        return np.nan
    threshold = zero_shot + fraction * full_gain
    return _fraction_to_ba(group, threshold)


def _n_to_ba(group: pd.DataFrame, threshold: float) -> float:
    reached = group.sort_values("calibration_fraction")
    reached = reached[reached["target_test_balanced_accuracy"] >= threshold]
    if reached.empty:
        return np.nan
    return float(reached.iloc[0]["n_calibration"])


def _fraction_to_ba(group: pd.DataFrame, threshold: float) -> float:
    reached = group.sort_values("calibration_fraction")
    reached = reached[reached["target_test_balanced_accuracy"] >= threshold]
    if reached.empty:
        return np.nan
    return float(reached.iloc[0]["calibration_fraction"])


def _fraction_suffix(fraction: float) -> str:
    return f"{int(round(fraction * 100)):03d}"


def _float_or_nan(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _bh_adjust(p_values: np.ndarray) -> np.ndarray:
    adjusted = np.full(len(p_values), np.nan, dtype=float)
    valid = np.isfinite(p_values)
    if not valid.any():
        return adjusted
    p = p_values[valid]
    order = np.argsort(p)
    ranked = p[order]
    n = len(ranked)
    scaled = ranked * n / np.arange(1, n + 1)
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(monotone, 0.0, 1.0)
    adjusted[valid] = out
    return adjusted


def _top_correlation(correlations: pd.DataFrame, *, source_only: bool, baseline_only: bool = False) -> dict:
    if correlations.empty:
        return {}
    df = correlations
    if source_only:
        df = df[df["predictor_kind"] == "source_neuromfa"]
    if baseline_only:
        df = df[df["predictor_kind"] == "baseline"]
    if df.empty:
        return {}
    return df.sort_values("spearman_abs", ascending=False).iloc[0].to_dict()


def _top_partial(partial: pd.DataFrame, *, control_set: str) -> dict:
    if partial.empty:
        return {}
    df = partial[partial["control_set"] == control_set]
    if df.empty:
        return {}
    return df.sort_values("p_value").iloc[0].to_dict()


if __name__ == "__main__":
    main()
