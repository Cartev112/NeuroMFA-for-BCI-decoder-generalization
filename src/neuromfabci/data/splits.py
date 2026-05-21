from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class CrossSessionSplit:
    subject: int
    train_session: str
    validation_fraction: float
    test_session: str


@dataclass(frozen=True)
class LeaveOneSubjectOutSplit:
    held_out_subject: int
    train_subjects: tuple[int, ...]
    validation_fraction: float


def build_cross_session_splits(
    subjects: Iterable[int],
    *,
    train_session: str = "0train",
    test_session: str = "1test",
    validation_fraction: float = 0.2,
) -> list[CrossSessionSplit]:
    return [
        CrossSessionSplit(
            subject=int(subject),
            train_session=train_session,
            validation_fraction=float(validation_fraction),
            test_session=test_session,
        )
        for subject in subjects
    ]


def build_loso_splits(
    subjects: Iterable[int],
    *,
    validation_fraction: float = 0.2,
) -> list[LeaveOneSubjectOutSplit]:
    subject_tuple = tuple(int(subject) for subject in subjects)
    return [
        LeaveOneSubjectOutSplit(
            held_out_subject=subject,
            train_subjects=tuple(candidate for candidate in subject_tuple if candidate != subject),
            validation_fraction=float(validation_fraction),
        )
        for subject in subject_tuple
    ]
