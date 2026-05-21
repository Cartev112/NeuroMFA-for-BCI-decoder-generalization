from neuromfabci.train.checkpointing import should_checkpoint


def test_checkpoint_schedule_matches_plan() -> None:
    assert should_checkpoint(1)
    assert should_checkpoint(20)
    assert should_checkpoint(25)
    assert not should_checkpoint(26)
    assert should_checkpoint(30)
