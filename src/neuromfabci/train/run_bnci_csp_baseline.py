from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from neuromfabci.data.bnci import build_bnci_cross_session_loaders
from neuromfabci.train.classical import evaluate_classical, fit_csp_lda
from neuromfabci.utils import json_safe


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CSP+LDA sanity baseline on BNCI2014_001.")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--subjects", type=int, nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--n-components", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output-dir", default="results/bnci_csp_baseline")
    args = parser.parse_args()

    subjects = args.subjects or [args.subject]
    output_dir = Path(args.output_dir)
    rows = []
    for subject in subjects:
        payload = _run_one(
            subject=subject,
            batch_size=args.batch_size,
            n_components=args.n_components,
            seed=args.seed,
        )
        safe_payload = json_safe(payload)
        output_path = output_dir / f"subject_{subject:02d}_summary.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(safe_payload, allow_nan=False, indent=2, sort_keys=True), encoding="utf-8")
        rows.append(_row_from_payload(safe_payload))
        print(json.dumps(_short_status(safe_payload), allow_nan=False, sort_keys=True))

    if len(rows) > 1:
        tables_dir = output_dir / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        per_subject = pd.DataFrame(rows).sort_values("subject")
        per_subject.to_csv(tables_dir / "csp_lda_per_subject.csv", index=False)
        summary = {
            "subjects": [int(subject) for subject in subjects],
            "n_subjects": int(len(subjects)),
            "mean_test_balanced_accuracy": float(per_subject["test_balanced_accuracy"].mean()),
            "std_test_balanced_accuracy": float(per_subject["test_balanced_accuracy"].std(ddof=1)),
            "mean_validation_balanced_accuracy": float(per_subject["validation_balanced_accuracy"].mean()),
            "mean_test_macro_f1": float(per_subject["test_macro_f1"].mean()),
            "mean_test_cohen_kappa": float(per_subject["test_cohen_kappa"].mean()),
            "n_components": int(args.n_components),
            "seed": int(args.seed),
        }
        (tables_dir / "csp_lda_summary.json").write_text(
            json.dumps(json_safe(summary), allow_nan=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )


def _run_one(*, subject: int, batch_size: int, n_components: int, seed: int) -> dict:
    loaders = build_bnci_cross_session_loaders(
        subject_id=subject,
        batch_size=batch_size,
        seed=seed,
    )
    model = fit_csp_lda(loaders.train_loader, n_components=n_components, random_state=seed)
    return {
        "subject": int(subject),
        "metadata": loaders.metadata,
        "validation": evaluate_classical(model, loaders.validation_loader).to_dict(),
        "test": evaluate_classical(model, loaders.test_loader).to_dict(),
        "model": {
            "name": "CSP+LDA",
            "n_components": n_components,
        },
    }


def _row_from_payload(payload: dict) -> dict:
    return {
        "subject": int(payload["subject"]),
        "validation_balanced_accuracy": payload["validation"]["balanced_accuracy"],
        "validation_macro_f1": payload["validation"]["macro_f1"],
        "validation_cohen_kappa": payload["validation"]["cohen_kappa"],
        "test_balanced_accuracy": payload["test"]["balanced_accuracy"],
        "test_macro_f1": payload["test"]["macro_f1"],
        "test_cohen_kappa": payload["test"]["cohen_kappa"],
        "n_components": payload["model"]["n_components"],
        "train_session": payload["metadata"]["train_session"],
        "test_session": payload["metadata"]["test_session"],
    }


def _short_status(payload: dict) -> dict:
    return {
        "subject": int(payload["subject"]),
        "validation_balanced_accuracy": payload["validation"]["balanced_accuracy"],
        "test_balanced_accuracy": payload["test"]["balanced_accuracy"],
        "test_macro_f1": payload["test"]["macro_f1"],
    }


if __name__ == "__main__":
    main()
