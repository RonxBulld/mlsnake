"""Dueling DQN/QR-DQN backbones for Snake observations."""

from __future__ import annotations

from typing import Iterable, List, Tuple

import torch
import torch.nn as nn

from .mlp import make_mlp
from .noisy import NoisyLinear


def _build_conv_encoder(
    in_shape: Tuple[int, int, int],
    kernels: Iterable[int],
    strides: Iterable[int],
    filters: Iterable[int],
) -> tuple[nn.Sequential, int]:
    c, h, w = in_shape
    ks = list(kernels)
    st = list(strides)
    ch = list(filters)
    assert len(ks) == len(st) == len(ch)

    layers: List[nn.Module] = []
    prev_c = c
    cur_h, cur_w = h, w
    for k, s, f in zip(ks, st, ch):
        pad = k // 2  # keep spatial size for stride=1
        layers.append(nn.Conv2d(prev_c, f, kernel_size=k, stride=s, padding=pad))
        layers.append(nn.ReLU())
        prev_c = f
        cur_h = (cur_h + 2 * pad - k) // s + 1
        cur_w = (cur_w + 2 * pad - k) // s + 1
    conv = nn.Sequential(*layers)
    return conv, int(prev_c * cur_h * cur_w)


def _normalize_obs(obs: torch.Tensor) -> torch.Tensor:
    # Inputs are usually uint8 frame stacks; normalize only when needed.
    if obs.dtype == torch.uint8:
        return obs.float().div_(255.0)
    return obs


def _coord_grid(height: int, width: int) -> torch.Tensor:
    """Build a normalized XY grid for small board observations."""

    y = torch.linspace(-1.0, 1.0, steps=int(height), dtype=torch.float32)
    x = torch.linspace(-1.0, 1.0, steps=int(width), dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((grid_x, grid_y), dim=0).unsqueeze(0)


class DuelingDQN(nn.Module):
    """Dueling DQN network outputting scalar Q values per action."""

    # DQN uses different encode() than QRDuelingDQN — see below for the
    # spatial-attention variant.

    def __init__(
        self,
        in_shape: Tuple[int, int, int],  # (C, H, W)
        n_actions: int,
        kernels: Iterable[int] = (3, 3, 3),
        strides: Iterable[int] = (1, 1, 2),
        filters: Iterable[int] = (8, 16, 32),
        fc_hidden: Iterable[int] = (32, 16),
        activation: str = "relu",
        use_noisy: bool = False,
        noisy_std_init: float = 0.5,
        use_coord_channels: bool = False,
        use_spatial_attention: bool = False,
    ) -> None:
        super().__init__()
        hidden = list(fc_hidden)
        self.use_coord_channels = bool(use_coord_channels)
        self.use_spatial_attention = bool(use_spatial_attention)
        conv_in_shape = (
            int(in_shape[0]) + (2 if self.use_coord_channels else 0),
            int(in_shape[1]),
            int(in_shape[2]),
        )
        self.register_buffer(
            "_coord_channels",
            _coord_grid(int(in_shape[1]), int(in_shape[2])),
            persistent=False,
        )
        self.conv, conv_out_dim = _build_conv_encoder(conv_in_shape, kernels, strides, filters)
        # Optional 1-layer multi-head self-attention after the conv encoder.
        # Treats each spatial position as a token; adds ~16K params for
        # global receptive field on a 10×10 board (vs conv's ~7×7 local RF).
        if self.use_spatial_attention:
            attn_dim = int(list(filters)[-1])  # conv output channels, not flattened
            self.attn_norm = nn.LayerNorm(attn_dim)
            self.attn = nn.MultiheadAttention(
                embed_dim=attn_dim, num_heads=4, batch_first=True,
            )
        self.fc_trunk = make_mlp(
            [conv_out_dim] + hidden,
            activation,
            use_noisy=bool(use_noisy),
            noisy_std_init=float(noisy_std_init),
        )
        last = hidden[-1] if len(hidden) > 0 else conv_out_dim
        self.latent_dim = int(last)
        self.adv = make_mlp(
            [last],
            activation,
            out_dim=n_actions,
            use_noisy=bool(use_noisy),
            noisy_std_init=float(noisy_std_init),
        )
        self.val = make_mlp(
            [last],
            activation,
            out_dim=1,
            use_noisy=bool(use_noisy),
            noisy_std_init=float(noisy_std_init),
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations into the shared post-trunk latent."""

        x = _normalize_obs(obs)
        if self.use_coord_channels:
            coord = self._coord_channels.expand(int(x.shape[0]), -1, -1, -1)
            x = torch.cat((x, coord), dim=1)
        x = self.conv(x)
        if self.use_spatial_attention:
            b, c, h, w = x.shape
            tokens = x.view(b, c, h * w).transpose(1, 2)
            tokens = self.attn_norm(tokens)
            tokens, _ = self.attn(tokens, tokens, tokens)
            x = tokens.transpose(1, 2).contiguous().view(b, c, h, w)
        x = x.view(x.size(0), -1)
        return self.fc_trunk(x)

    def forward_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode scalar Q-values from a shared latent tensor."""

        x = latent
        adv = self.adv(x)
        val = self.val(x)
        return val + adv - adv.mean(dim=1, keepdim=True)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward_from_latent(self.encode(obs))

    def reset_noise(self) -> None:
        """Reset NoisyNet noise buffers (no-op for non-noisy models)."""
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()


class DuelingQRDQN(nn.Module):
    """Dueling QR-DQN network outputting quantiles with shape (B, A, N)."""

    def __init__(
        self,
        in_shape: Tuple[int, int, int],  # (C, H, W)
        n_actions: int,
        num_quantiles: int = 51,
        kernels: Iterable[int] = (3, 3, 3),
        strides: Iterable[int] = (1, 1, 2),
        filters: Iterable[int] = (8, 16, 32),
        fc_hidden: Iterable[int] = (32, 16),
        activation: str = "relu",
        use_noisy: bool = False,
        noisy_std_init: float = 0.5,
        use_coord_channels: bool = False,
        use_spatial_attention: bool = False,
    ) -> None:
        super().__init__()
        self.num_quantiles = int(num_quantiles)
        self.n_actions = int(n_actions)
        self.use_spatial_attention = bool(use_spatial_attention)
        hidden = list(fc_hidden)
        self.use_coord_channels = bool(use_coord_channels)
        conv_in_shape = (
            int(in_shape[0]) + (2 if self.use_coord_channels else 0),
            int(in_shape[1]),
            int(in_shape[2]),
        )
        self.register_buffer(
            "_coord_channels",
            _coord_grid(int(in_shape[1]), int(in_shape[2])),
            persistent=False,
        )
        self.conv, conv_out_dim = _build_conv_encoder(conv_in_shape, kernels, strides, filters)
        # Spatial self-attention (shared with DuelingDQN pattern).
        if self.use_spatial_attention:
            attn_dim = int(list(filters)[-1])  # conv output channels, not flattened
            self.attn_norm = nn.LayerNorm(attn_dim)
            self.attn = nn.MultiheadAttention(
                embed_dim=attn_dim, num_heads=4, batch_first=True,
            )
        self.fc_trunk = make_mlp(
            [conv_out_dim] + hidden,
            activation,
            use_noisy=bool(use_noisy),
            noisy_std_init=float(noisy_std_init),
        )
        last = hidden[-1] if len(hidden) > 0 else conv_out_dim
        self.latent_dim = int(last)
        self.adv = make_mlp(
            [last],
            activation,
            out_dim=n_actions * self.num_quantiles,
            use_noisy=bool(use_noisy),
            noisy_std_init=float(noisy_std_init),
        )
        self.val = make_mlp(
            [last],
            activation,
            out_dim=self.num_quantiles,
            use_noisy=bool(use_noisy),
            noisy_std_init=float(noisy_std_init),
        )

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations into the shared post-trunk latent."""

        x = _normalize_obs(obs)
        if self.use_coord_channels:
            coord = self._coord_channels.expand(int(x.shape[0]), -1, -1, -1)
            x = torch.cat((x, coord), dim=1)
        x = self.conv(x)
        if self.use_spatial_attention:
            b, c, h, w = x.shape
            tokens = x.view(b, c, h * w).transpose(1, 2)
            tokens = self.attn_norm(tokens)
            tokens, _ = self.attn(tokens, tokens, tokens)
            x = tokens.transpose(1, 2).contiguous().view(b, c, h, w)
        x = x.view(x.size(0), -1)
        return self.fc_trunk(x)

    def forward_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode quantile distributions from a shared latent tensor."""

        x = latent
        b = x.size(0)
        n = self.num_quantiles
        a = self.n_actions

        adv = self.adv(x).view(b, a, n)
        val = self.val(x).view(b, 1, n)
        return val + adv - adv.mean(dim=1, keepdim=True)

    def forward_with_latent(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return both the quantile output and the shared latent."""

        latent = self.encode(obs)
        return self.forward_from_latent(latent), latent

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.forward_from_latent(self.encode(obs))

    def reset_noise(self) -> None:
        """Reset NoisyNet noise buffers (no-op for non-noisy models)."""
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()
