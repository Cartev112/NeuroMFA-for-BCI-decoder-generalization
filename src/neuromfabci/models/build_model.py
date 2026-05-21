from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    name: str
    n_channels: int = 22
    n_outputs: int = 4
    n_times: int = 400


class TinyEEGConvNet(nn.Module):
    """Small fallback decoder used for smoke tests and toy NeuroMFA runs."""

    def __init__(self, n_channels: int = 22, n_outputs: int = 4, n_times: int = 400):
        super().__init__()
        self.temporal = nn.Conv2d(1, 8, kernel_size=(1, 25), padding=(0, 12), bias=False)
        self.spatial = nn.Conv2d(8, 16, kernel_size=(n_channels, 1), groups=8, bias=False)
        self.activation = nn.ELU()
        self.pool = nn.AvgPool2d(kernel_size=(1, 4))
        pooled_times = n_times // 4
        self.classifier = nn.Linear(16 * pooled_times, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        x = self.temporal(x)
        x = self.spatial(x)
        x = self.activation(x)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


def build_model(config: ModelConfig | dict) -> nn.Module:
    if isinstance(config, dict):
        config = ModelConfig(**config)

    name = config.name.lower()
    if name in {"tiny", "tiny_eegconvnet"}:
        return TinyEEGConvNet(config.n_channels, config.n_outputs, config.n_times)

    try:
        from braindecode.models import Deep4Net, EEGNetv4, ShallowFBCSPNet
    except ImportError as exc:
        raise RuntimeError(
            "Braindecode is required for EEGNet, ShallowConvNet, and Deep4Net. "
            "Use model name `tiny` for smoke tests or install `pip install -e .[eeg]`."
        ) from exc

    if name == "eegnet":
        return EEGNetv4(
            n_chans=config.n_channels,
            n_outputs=config.n_outputs,
            n_times=config.n_times,
            final_conv_length="auto",
        )
    if name in {"shallowconvnet", "shallowfbcspnet"}:
        return ShallowFBCSPNet(
            n_chans=config.n_channels,
            n_outputs=config.n_outputs,
            n_times=config.n_times,
            final_conv_length="auto",
        )
    if name in {"deep4net", "deepconvnet"}:
        return Deep4Net(
            n_chans=config.n_channels,
            n_outputs=config.n_outputs,
            n_times=config.n_times,
            final_conv_length="auto",
        )
    raise ValueError(f"Unknown model name: {config.name}")
