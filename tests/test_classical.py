import torch
from torch.utils.data import DataLoader, TensorDataset

from neuromfabci.train.classical import dataloader_to_numpy


def test_dataloader_to_numpy_strips_singleton_model_axis() -> None:
    x = torch.randn(5, 1, 4, 64)
    y = torch.arange(5) % 2
    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    x_np, y_np = dataloader_to_numpy(loader)

    assert x_np.shape == (5, 4, 64)
    assert y_np.tolist() == [0, 1, 0, 1, 0]
