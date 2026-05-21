from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from neuromfabci.data.load_moabb import load_bnci2014_001


@dataclass(frozen=True)
class BNCICrossSessionData:
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader
    n_channels: int
    n_times: int
    n_outputs: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BNCILOSOData:
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader
    n_channels: int
    n_times: int
    n_outputs: int
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BNCICalibrationData:
    source_train_loader: DataLoader
    source_validation_loader: DataLoader
    target_test_loader: DataLoader
    windows: Any
    target_train_indices: list[int]
    target_train_targets: list[int]
    source_validation_indices: list[int]
    batch_size: int
    num_workers: int
    n_channels: int
    n_times: int
    n_outputs: int
    metadata: dict[str, Any]


def build_bnci_cross_session_loaders(
    *,
    subject_id: int = 1,
    batch_size: int = 64,
    validation_fraction: float = 0.2,
    target_sfreq: float = 100.0,
    low_cut_hz: float = 4.0,
    high_cut_hz: float = 40.0,
    window_size_samples: int | None = None,
    seed: int = 1,
    num_workers: int = 0,
) -> BNCICrossSessionData:
    """Load BNCI2014_001 and return subject cross-session DataLoaders."""

    from braindecode.preprocessing import Preprocessor, create_windows_from_events, preprocess

    dataset = load_bnci2014_001([subject_id])
    preprocessors = [
        Preprocessor("pick_types", apply_on_array=False, eeg=True, meg=False, stim=False),
        Preprocessor(scale_to_microvolts, apply_on_array=True),
        Preprocessor("filter", apply_on_array=False, l_freq=low_cut_hz, h_freq=high_cut_hz),
        Preprocessor("resample", apply_on_array=False, sfreq=target_sfreq),
    ]
    preprocess(dataset, preprocessors, n_jobs=1)

    n_times = int(window_size_samples or round(4.0 * target_sfreq))
    windows = create_windows_from_events(
        dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=n_times,
        window_stride_samples=n_times,
        drop_last_window=False,
        preload=True,
        on_missing="warn",
    )

    by_session = windows.split("session")
    train_key, test_key = _resolve_train_test_sessions(by_session.keys())
    train_windows = by_session[train_key]
    test_windows = by_session[test_key]
    train_subset, validation_subset = _train_validation_split(train_windows, validation_fraction, seed)

    sample_x, sample_y = train_subset[0][:2]
    n_channels = int(sample_x.shape[-2])
    inferred_n_times = int(sample_x.shape[-1])
    n_outputs = int(_count_outputs(windows))

    return BNCICrossSessionData(
        train_loader=DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        validation_loader=DataLoader(validation_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        test_loader=DataLoader(test_windows, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        n_channels=n_channels,
        n_times=inferred_n_times,
        n_outputs=n_outputs,
        metadata={
            "subject_id": subject_id,
            "train_session": train_key,
            "test_session": test_key,
            "target_sfreq": target_sfreq,
            "bandpass_hz": [low_cut_hz, high_cut_hz],
            "window_size_samples": inferred_n_times,
            "n_train": len(train_subset),
            "n_validation": len(validation_subset),
            "n_test": len(test_windows),
        },
    )


def build_bnci_calibration_data(
    *,
    held_out_subject: int,
    subject_ids: list[int] | None = None,
    batch_size: int = 64,
    source_validation_fraction: float = 0.2,
    target_sfreq: float = 100.0,
    low_cut_hz: float = 4.0,
    high_cut_hz: float = 40.0,
    window_size_samples: int | None = None,
    seed: int = 1,
    num_workers: int = 0,
) -> BNCICalibrationData:
    """Load BNCI2014_001 for source pretraining plus target-subject calibration."""

    from braindecode.preprocessing import Preprocessor, create_windows_from_events, preprocess

    subject_ids = subject_ids or list(range(1, 10))
    if held_out_subject not in subject_ids:
        raise ValueError("held_out_subject must be included in subject_ids.")

    dataset = load_bnci2014_001(subject_ids)
    preprocessors = [
        Preprocessor("pick_types", apply_on_array=False, eeg=True, meg=False, stim=False),
        Preprocessor(scale_to_microvolts, apply_on_array=True),
        Preprocessor("filter", apply_on_array=False, l_freq=low_cut_hz, h_freq=high_cut_hz),
        Preprocessor("resample", apply_on_array=False, sfreq=target_sfreq),
    ]
    preprocess(dataset, preprocessors, n_jobs=1)

    n_times = int(window_size_samples or round(4.0 * target_sfreq))
    windows = create_windows_from_events(
        dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=n_times,
        window_stride_samples=n_times,
        drop_last_window=False,
        preload=True,
        on_missing="warn",
    )

    metadata = windows.get_metadata().reset_index(drop=True)
    subjects = metadata["subject"].astype(int).to_numpy()
    sessions = metadata["session"].astype(str).to_numpy()
    targets = metadata["target"].astype(int).to_numpy()
    train_session, test_session = _resolve_train_test_sessions(set(sessions.tolist()))

    source_indices = np.flatnonzero(subjects != held_out_subject)
    target_train_indices = np.flatnonzero((subjects == held_out_subject) & (sessions == train_session))
    target_test_indices = np.flatnonzero((subjects == held_out_subject) & (sessions == test_session))
    if source_indices.size == 0 or target_train_indices.size == 0 or target_test_indices.size == 0:
        raise ValueError("Calibration split must contain source, target-train, and target-test windows.")

    source_train_indices, source_validation_indices = _split_indices(source_indices, source_validation_fraction, seed)
    source_train_subset = Subset(windows, source_train_indices)
    source_validation_subset = Subset(windows, source_validation_indices)
    target_test_subset = Subset(windows, target_test_indices.astype(int).tolist())

    sample_x, _sample_y = source_train_subset[0][:2]
    n_channels = int(sample_x.shape[-2])
    inferred_n_times = int(sample_x.shape[-1])
    n_outputs = int(metadata["target"].max()) + 1
    source_subjects = sorted(int(subject) for subject in set(subjects.tolist()) if subject != held_out_subject)

    generator = torch.Generator()
    generator.manual_seed(seed)
    return BNCICalibrationData(
        source_train_loader=DataLoader(
            source_train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
        ),
        source_validation_loader=DataLoader(source_validation_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        target_test_loader=DataLoader(target_test_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        windows=windows,
        target_train_indices=target_train_indices.astype(int).tolist(),
        target_train_targets=targets[target_train_indices].astype(int).tolist(),
        source_validation_indices=source_validation_indices,
        batch_size=batch_size,
        num_workers=num_workers,
        n_channels=n_channels,
        n_times=inferred_n_times,
        n_outputs=n_outputs,
        metadata={
            "held_out_subject": held_out_subject,
            "source_subjects": source_subjects,
            "target_train_session": train_session,
            "target_test_session": test_session,
            "target_sfreq": target_sfreq,
            "bandpass_hz": [low_cut_hz, high_cut_hz],
            "window_size_samples": inferred_n_times,
            "n_source_train": len(source_train_subset),
            "n_source_validation": len(source_validation_subset),
            "n_target_train_available": len(target_train_indices),
            "n_target_test": len(target_test_subset),
            "source_validation_fraction": source_validation_fraction,
            "split_seed": seed,
        },
    )


def build_target_calibration_loaders(
    data: BNCICalibrationData,
    *,
    calibration_fraction: float,
    seed: int,
) -> tuple[DataLoader | None, DataLoader, dict[str, Any]]:
    """Return target calibration and validation loaders for a calibration fraction."""

    selected, heldout = _stratified_fraction_indices(
        data.target_train_indices,
        data.target_train_targets,
        fraction=calibration_fraction,
        seed=seed,
    )
    calibration_loader = None
    if selected:
        generator = torch.Generator()
        generator.manual_seed(seed)
        calibration_loader = DataLoader(
            Subset(data.windows, selected),
            batch_size=data.batch_size,
            shuffle=True,
            num_workers=data.num_workers,
            generator=generator,
        )

    validation_indices = heldout if heldout else data.source_validation_indices
    validation_scope = "target_train_heldout" if heldout else "source_validation"
    validation_loader = DataLoader(
        Subset(data.windows, validation_indices),
        batch_size=data.batch_size,
        shuffle=False,
        num_workers=data.num_workers,
    )
    return calibration_loader, validation_loader, {
        "calibration_fraction": calibration_fraction,
        "n_calibration": len(selected),
        "n_target_validation": len(heldout),
        "adaptation_validation_scope": validation_scope,
    }


def build_bnci_loso_loaders(
    *,
    held_out_subject: int,
    subject_ids: list[int] | None = None,
    batch_size: int = 64,
    validation_fraction: float = 0.2,
    target_sfreq: float = 100.0,
    low_cut_hz: float = 4.0,
    high_cut_hz: float = 40.0,
    window_size_samples: int | None = None,
    seed: int = 1,
    num_workers: int = 0,
) -> BNCILOSOData:
    """Load BNCI2014_001 and return leave-one-subject-out DataLoaders."""

    from braindecode.preprocessing import Preprocessor, create_windows_from_events, preprocess

    subject_ids = subject_ids or list(range(1, 10))
    if held_out_subject not in subject_ids:
        raise ValueError("held_out_subject must be included in subject_ids.")

    dataset = load_bnci2014_001(subject_ids)
    preprocessors = [
        Preprocessor("pick_types", apply_on_array=False, eeg=True, meg=False, stim=False),
        Preprocessor(scale_to_microvolts, apply_on_array=True),
        Preprocessor("filter", apply_on_array=False, l_freq=low_cut_hz, h_freq=high_cut_hz),
        Preprocessor("resample", apply_on_array=False, sfreq=target_sfreq),
    ]
    preprocess(dataset, preprocessors, n_jobs=1)

    n_times = int(window_size_samples or round(4.0 * target_sfreq))
    windows = create_windows_from_events(
        dataset,
        trial_start_offset_samples=0,
        trial_stop_offset_samples=0,
        window_size_samples=n_times,
        window_stride_samples=n_times,
        drop_last_window=False,
        preload=True,
        on_missing="warn",
    )

    metadata = windows.get_metadata().reset_index(drop=True)
    subjects = metadata["subject"].astype(int).to_numpy()
    source_indices = np.flatnonzero(subjects != held_out_subject)
    target_indices = np.flatnonzero(subjects == held_out_subject)
    if source_indices.size == 0 or target_indices.size == 0:
        raise ValueError("LOSO split must contain source and target windows.")

    train_indices, validation_indices = _split_indices(source_indices, validation_fraction, seed)
    train_subset = Subset(windows, train_indices)
    validation_subset = Subset(windows, validation_indices)
    test_subset = Subset(windows, target_indices.astype(int).tolist())

    sample_x, _sample_y = train_subset[0][:2]
    n_channels = int(sample_x.shape[-2])
    inferred_n_times = int(sample_x.shape[-1])
    n_outputs = int(metadata["target"].max()) + 1
    source_subjects = sorted(int(subject) for subject in set(subjects.tolist()) if subject != held_out_subject)

    generator = torch.Generator()
    generator.manual_seed(seed)
    return BNCILOSOData(
        train_loader=DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
        ),
        validation_loader=DataLoader(validation_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        test_loader=DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        n_channels=n_channels,
        n_times=inferred_n_times,
        n_outputs=n_outputs,
        metadata={
            "held_out_subject": held_out_subject,
            "source_subjects": source_subjects,
            "target_sfreq": target_sfreq,
            "bandpass_hz": [low_cut_hz, high_cut_hz],
            "window_size_samples": inferred_n_times,
            "n_train": len(train_subset),
            "n_validation": len(validation_subset),
            "n_test": len(test_subset),
            "validation_fraction": validation_fraction,
            "split_seed": seed,
            "sessions_included": sorted(str(value) for value in metadata["session"].unique().tolist()),
        },
    )


def _resolve_train_test_sessions(session_keys) -> tuple[str, str]:
    keys = [str(key) for key in session_keys]
    lower_to_original = {key.lower(): key for key in keys}
    for train_candidate, test_candidate in (("0train", "1test"), ("session_t", "session_e")):
        if train_candidate in lower_to_original and test_candidate in lower_to_original:
            return lower_to_original[train_candidate], lower_to_original[test_candidate]
    if len(keys) < 2:
        raise ValueError(f"Expected at least two sessions, found {keys!r}.")
    return sorted(keys)[0], sorted(keys)[1]


def _train_validation_split(dataset, validation_fraction: float, seed: int) -> tuple[Subset, Subset]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    indices = np.arange(len(dataset))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    n_validation = max(1, int(round(len(indices) * validation_fraction)))
    validation_indices = sorted(indices[:n_validation].astype(int).tolist())
    train_indices = sorted(indices[n_validation:].astype(int).tolist())
    if not train_indices:
        raise ValueError("Validation split left no training samples.")
    return Subset(dataset, train_indices), Subset(dataset, validation_indices)


def _split_indices(indices: np.ndarray, validation_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    shuffled = np.asarray(indices, dtype=int).copy()
    rng = np.random.default_rng(seed)
    rng.shuffle(shuffled)
    n_validation = max(1, int(round(len(shuffled) * validation_fraction)))
    validation_indices = sorted(shuffled[:n_validation].astype(int).tolist())
    train_indices = sorted(shuffled[n_validation:].astype(int).tolist())
    if not train_indices:
        raise ValueError("Validation split left no training samples.")
    return train_indices, validation_indices


def _stratified_fraction_indices(
    indices: list[int],
    targets: list[int],
    *,
    fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1.")
    pairs = list(zip(indices, targets))
    if fraction == 0.0:
        return [], sorted(indices)
    if fraction == 1.0:
        return sorted(indices), []

    rng = np.random.default_rng(seed)
    selected: list[int] = []
    heldout: list[int] = []
    for target in sorted(set(targets)):
        class_indices = [idx for idx, label in pairs if label == target]
        shuffled = np.asarray(class_indices, dtype=int)
        rng.shuffle(shuffled)
        n_selected = min(len(shuffled), max(1, int(round(len(shuffled) * fraction))))
        selected.extend(shuffled[:n_selected].astype(int).tolist())
        heldout.extend(shuffled[n_selected:].astype(int).tolist())
    return sorted(selected), sorted(heldout)


def _count_outputs(windows) -> int:
    labels = set()
    for dataset in windows.datasets:
        try:
            labels.update(int(value) for value in dataset.y)
        except AttributeError:
            continue
    if labels:
        return max(labels) + 1
    metadata = windows.get_metadata()
    if "target" in metadata:
        return int(metadata["target"].max()) + 1
    raise ValueError("Could not infer number of output classes from BNCI windows.")


def scale_to_microvolts(data):
    return data * 1e6
