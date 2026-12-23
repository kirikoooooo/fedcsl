"""TS2Vec encoder and hierarchical contrastive objective.

Adapted for this repository from the official TS2Vec implementation
(Yue et al., AAAI 2022, https://github.com/zhihanyue/ts2vec). The public
surface is intentionally small so it can be used as a FedAvg client model.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class _SamePadConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.remove = 1 if self.receptive_field % 2 == 0 else 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, : -self.remove]
        return out


class _ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        *,
        final: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = _SamePadConv(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = _SamePadConv(out_channels, out_channels, kernel_size, dilation)
        self.projector = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels or final
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.projector is None else self.projector(x)
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        return x + residual


class _DilatedConvEncoder(nn.Module):
    def __init__(self, in_channels: int, channels: List[int], kernel_size: int) -> None:
        super().__init__()
        layers = []
        for idx, out_channels in enumerate(channels):
            layers.append(
                _ConvBlock(
                    channels[idx - 1] if idx > 0 else in_channels,
                    out_channels,
                    kernel_size,
                    dilation=2 ** idx,
                    final=(idx == len(channels) - 1),
                )
            )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _instance_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    batch_size, seq_len = z1.size(0), z1.size(1)
    if batch_size == 1:
        return z1.new_tensor(0.0)
    stacked = torch.cat([z1, z2], dim=0).transpose(0, 1)
    similarity = torch.matmul(stacked, stacked.transpose(1, 2))
    logits = torch.tril(similarity, diagonal=-1)[:, :, :-1]
    logits += torch.triu(similarity, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    indices = torch.arange(batch_size, device=z1.device)
    loss = (
        logits[:, indices, batch_size + indices - 1].mean()
        + logits[:, batch_size + indices, indices].mean()
    ) / 2.0
    return loss


def _temporal_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    seq_len = z1.size(1)
    if seq_len == 1:
        return z1.new_tensor(0.0)
    stacked = torch.cat([z1, z2], dim=1)
    similarity = torch.matmul(stacked, stacked.transpose(1, 2))
    logits = torch.tril(similarity, diagonal=-1)[:, :, :-1]
    logits += torch.triu(similarity, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    indices = torch.arange(seq_len, device=z1.device)
    loss = (
        logits[:, indices, seq_len + indices - 1].mean()
        + logits[:, seq_len + indices, indices].mean()
    ) / 2.0
    return loss


def hierarchical_contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    *,
    alpha: float = 0.5,
    temporal_unit: int = 0,
) -> torch.Tensor:
    loss = z1.new_tensor(0.0)
    depth = 0
    while z1.size(1) > 1:
        if alpha != 0.0:
            loss = loss + alpha * _instance_contrastive_loss(z1, z2)
        if depth >= temporal_unit and (1.0 - alpha) != 0.0:
            loss = loss + (1.0 - alpha) * _temporal_contrastive_loss(z1, z2)
        depth += 1
        z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
        z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
    if z1.size(1) == 1:
        if alpha != 0.0:
            loss = loss + alpha * _instance_contrastive_loss(z1, z2)
        depth += 1
    return loss / max(depth, 1)


def _binomial_mask(
    batch_size: int,
    seq_len: int,
    *,
    ratio: float,
    device: torch.device,
) -> torch.Tensor:
    keep = torch.rand(batch_size, seq_len, device=device) >= float(ratio)
    empty = ~keep.any(dim=1)
    if empty.any():
        keep[empty, -1] = True
    return keep


class TS2VecEncoder(nn.Module):
    """Dilated temporal CNN with TS2Vec's hierarchical contrastive loss."""

    def __init__(
        self,
        *,
        in_channels: int,
        seq_len: int,
        output_dims: int = 64,
        hidden_dims: int = 64,
        depth: int = 6,
        kernel_size: int = 3,
        mask_ratio: float = 0.1,
        alpha: float = 0.5,
        temporal_unit: int = 0,
        to_cuda: bool = False,
    ) -> None:
        super().__init__()
        self.method = "ts2vec"
        self.in_channels = int(in_channels)
        self.seq_len = int(seq_len)
        self.output_dims = int(output_dims)
        self.hidden_dims = int(hidden_dims)
        self.mask_ratio = float(mask_ratio)
        self.alpha = float(alpha)
        self.temporal_unit = int(temporal_unit)
        self.feature_dim = self.output_dims
        self.input_fc = nn.Linear(self.in_channels, self.hidden_dims)
        self.feature_extractor = _DilatedConvEncoder(
            self.hidden_dims,
            [self.hidden_dims] * int(depth) + [self.output_dims],
            int(kernel_size),
        )
        self.repr_dropout = nn.Dropout(0.1)
        self._to_cuda = bool(to_cuda) and torch.cuda.is_available()
        if self._to_cuda:
            self.cuda()

    @property
    def aggregated_param_names(self) -> List[str]:
        return [name for name, _ in self.named_parameters()]

    def encode_timesteps(
        self,
        x: torch.Tensor,
        *,
        mask_ratio: float | None = None,
    ) -> torch.Tensor:
        # x: (B, C, T) -> (B, T, D)
        x = x.transpose(1, 2)
        hidden = self.input_fc(x)
        ratio = self.mask_ratio if mask_ratio is None else float(mask_ratio)
        if self.training and ratio > 0.0:
            keep = _binomial_mask(
                hidden.size(0), hidden.size(1), ratio=ratio, device=hidden.device
            )
            hidden = hidden.masked_fill(~keep.unsqueeze(-1), 0.0)
        hidden = hidden.transpose(1, 2)
        hidden = self.repr_dropout(self.feature_extractor(hidden))
        return hidden.transpose(1, 2)

    def get_last_features(self, x: torch.Tensor, detach: bool = False) -> torch.Tensor:
        timesteps = self.encode_timesteps(x, mask_ratio=0.0)
        features = timesteps.max(dim=1).values
        if detach:
            features = features.detach()
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.get_last_features(x, detach=False)

    def ssl_loss(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _channels, seq_len = x.shape
        crop_len = int(
            np.random.randint(
                low=2 ** (self.temporal_unit + 1),
                high=seq_len + 1,
            )
        )
        crop_left = int(np.random.randint(seq_len - crop_len + 1))
        crop_right = crop_left + crop_len
        crop_extended_left = int(np.random.randint(crop_left + 1))
        crop_extended_right = int(np.random.randint(crop_right, seq_len + 1))
        offsets = np.random.randint(
            low=-crop_extended_left,
            high=seq_len - crop_extended_right + 1,
            size=batch_size,
        )
        offsets_t = torch.as_tensor(offsets, dtype=torch.long, device=x.device)
        rows = torch.arange(batch_size, device=x.device).unsqueeze(1)

        def take(source: torch.Tensor, start: torch.Tensor, length: int) -> torch.Tensor:
            columns = start.unsqueeze(1) + torch.arange(
                length, device=x.device
            ).unsqueeze(0)
            return source[rows, columns]

        x_time_major = x.transpose(1, 2).contiguous()
        first = take(
            x_time_major,
            offsets_t + crop_extended_left,
            crop_extended_right - crop_extended_left,
        ).transpose(1, 2)
        second = take(
            x_time_major,
            offsets_t + crop_left,
            crop_extended_right - crop_left,
        ).transpose(1, 2)
        z1 = self.encode_timesteps(first)[:, -crop_len:]
        z2 = self.encode_timesteps(second)[:, :crop_len]
        return hierarchical_contrastive_loss(
            z1,
            z2,
            alpha=self.alpha,
            temporal_unit=self.temporal_unit,
        )

    @torch.no_grad()
    def transform(
        self,
        X,
        *,
        batch_size: int = 512,
        normalize: bool = True,
        result_type: str = "numpy",
    ):
        if not isinstance(X, torch.Tensor):
            X = torch.as_tensor(np.asarray(X), dtype=torch.float)
        self.eval()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X), batch_size=batch_size, shuffle=False
        )
        outputs = []
        for (batch,) in loader:
            if self._to_cuda:
                batch = batch.cuda()
            outputs.append(self.get_last_features(batch, detach=True).cpu())
        features = torch.cat(outputs, dim=0)
        if normalize:
            features = F.normalize(features, dim=1)
        if result_type == "tensor":
            return features
        return features.numpy()
