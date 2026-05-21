from neuromfabci.data.bnci import _split_indices, _stratified_fraction_indices
from neuromfabci.data.splits import build_cross_session_splits, build_loso_splits


def test_cross_session_splits_cover_subjects() -> None:
    splits = build_cross_session_splits([1, 2, 3])
    assert [split.subject for split in splits] == [1, 2, 3]
    assert all(split.train_session == "0train" for split in splits)
    assert all(split.test_session == "1test" for split in splits)


def test_loso_splits_hold_out_each_subject_once() -> None:
    splits = build_loso_splits([1, 2, 3])
    assert [split.held_out_subject for split in splits] == [1, 2, 3]
    assert splits[0].train_subjects == (2, 3)


def test_split_indices_is_reproducible_and_disjoint() -> None:
    train_a, validation_a = _split_indices(indices=list(range(20)), validation_fraction=0.25, seed=7)
    train_b, validation_b = _split_indices(indices=list(range(20)), validation_fraction=0.25, seed=7)

    assert train_a == train_b
    assert validation_a == validation_b
    assert len(validation_a) == 5
    assert set(train_a).isdisjoint(validation_a)
    assert sorted(train_a + validation_a) == list(range(20))


def test_stratified_fraction_indices_keeps_each_class_when_fraction_positive() -> None:
    indices = list(range(12))
    targets = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]

    selected, heldout = _stratified_fraction_indices(indices, targets, fraction=0.2, seed=3)

    selected_targets = [targets[indices.index(index)] for index in selected]
    assert sorted(set(selected_targets)) == [0, 1, 2, 3]
    assert len(selected) == 4
    assert set(selected).isdisjoint(heldout)
    assert sorted(selected + heldout) == indices
