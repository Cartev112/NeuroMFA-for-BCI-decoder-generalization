from __future__ import annotations


def require_moabb_stack() -> None:
    """Fail with a useful message if EEG data dependencies are not installed."""

    missing: list[str] = []
    for package in ("moabb", "mne", "braindecode"):
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Missing EEG data dependencies: {joined}. Install the optional EEG stack with "
            "`pip install -e .[eeg]` before running real BNCI/PhysioNet experiments."
        )


def load_bnci2014_001(subject_ids: list[int] | None = None):
    """Load BNCI2014_001 through Braindecode's MOABB wrapper.

    This is intentionally thin so the dependency-heavy dataset path is isolated
    from the core graph/NeuroMFA tests.
    """

    require_moabb_stack()
    from braindecode.datasets import MOABBDataset

    return MOABBDataset(dataset_name="BNCI2014_001", subject_ids=subject_ids)
