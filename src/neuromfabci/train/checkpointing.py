from __future__ import annotations


def should_checkpoint(epoch: int, *, first_n_every_epoch: int = 20, after_first_n_interval: int = 5) -> bool:
    """Return whether an epoch should be checkpointed for structural analysis."""

    if epoch <= 0:
        raise ValueError("epoch is 1-based and must be positive.")
    if epoch <= first_n_every_epoch:
        return True
    return (epoch - first_n_every_epoch) % after_first_n_interval == 0
