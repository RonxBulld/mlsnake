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


class DuelingDQN(nn.Module):
    """Dueling DQN network outputting scalar Q values per action."""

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
    ) -> None:
        super().__init__()
        hidden = list(fc_hidden)
        self.conv, conv_out_dim = _build_conv_encoder(in_shape, kernels, strides, filters)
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
        x = self.conv(x)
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
    ) -> None:
        super().__init__()
        self.num_quantiles = int(num_quantiles)
        self.n_actions = int(n_actions)
        hidden = list(fc_hidden)
        self.conv, conv_out_dim = _build_conv_encoder(in_shape, kernels, strides, filters)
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
        x = self.conv(x)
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
