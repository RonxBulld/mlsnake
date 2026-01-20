"""Dueling DQN backbone for CHW uint8 observations.

English: Simple conv net + dueling heads; normalizes inputs to [0,1].
中文：卷积特征提取 + Dueling 头；将 uint8 观测归一化到 [0,1]。
"""
from __future__ import annotations

from typing import Iterable, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_mlp(sizes: List[int], activation: str = "relu", out_dim: int | None = None) -> nn.Sequential:
    acts = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "elu": nn.ELU,
        "silu": nn.SiLU,
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
    }
    modules: List[nn.Module] = []
    for i in range(len(sizes) - 1):
        modules.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            modules.append(acts.get(activation, nn.ReLU)())
    if out_dim is not None:
        modules.append(nn.Linear(sizes[-1], out_dim))
    return nn.Sequential(*modules)


class DuelingDQN(nn.Module):
    def __init__(
        self,
        in_shape: Tuple[int, int, int],  # (C, H, W)
        n_actions: int,
        kernels: Iterable[int] = (3, 3, 3),
        strides: Iterable[int] = (1, 1, 2),
        filters: Iterable[int] = (8, 16, 32),
        fc_hidden: Iterable[int] = (32, 16),
        activation: str = "relu",
    ) -> None:
        super().__init__()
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
            # compute output size
            cur_h = (cur_h + 2 * pad - k) // s + 1
            cur_w = (cur_w + 2 * pad - k) // s + 1
        self.conv = nn.Sequential(*layers)

        conv_out_dim = prev_c * cur_h * cur_w
        self.fc_trunk = make_mlp([conv_out_dim] + list(fc_hidden), activation)

        last = list(fc_hidden)[-1] if len(fc_hidden) > 0 else conv_out_dim
        self.adv = make_mlp([last], activation, out_dim=n_actions)
        self.val = make_mlp([last], activation, out_dim=1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: (B, C, H, W) as uint8 or float
        if obs.dtype == torch.uint8:
            x = obs.float().div_(255.0)
        else:
            x = obs
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc_trunk(x)
        adv = self.adv(x)
        val = self.val(x)
        q = val + adv - adv.mean(dim=1, keepdim=True)
        return q


class DuelingQRDQN(nn.Module):
    """Dueling QR-DQN backbone that outputs quantile distributions.

    English: Same conv + trunk as DuelingDQN, but head predicts
    (n_actions, num_quantiles) per state for distributional RL.
    中文：与 DuelingDQN 共享卷积与 MLP 主干，但头部输出
    (动作数, 分位数数目) 的分布，用于 QR-DQN。
    """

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
    ) -> None:
        super().__init__()
        c, h, w = in_shape
        ks = list(kernels)
        st = list(strides)
        ch = list(filters)
        assert len(ks) == len(st) == len(ch)

        self.num_quantiles = int(num_quantiles)
        self.n_actions = int(n_actions)

        layers: List[nn.Module] = []
        prev_c = c
        cur_h, cur_w = h, w
        for k, s, f in zip(ks, st, ch):
            pad = k // 2  # keep spatial size for stride=1
            layers.append(nn.Conv2d(prev_c, f, kernel_size=k, stride=s, padding=pad))
            layers.append(nn.ReLU())
            prev_c = f
            # compute output size
            cur_h = (cur_h + 2 * pad - k) // s + 1
            cur_w = (cur_w + 2 * pad - k) // s + 1
        self.conv = nn.Sequential(*layers)

        conv_out_dim = prev_c * cur_h * cur_w
        self.fc_trunk = make_mlp([conv_out_dim] + list(fc_hidden), activation)

        last = list(fc_hidden)[-1] if len(fc_hidden) > 0 else conv_out_dim
        # Value head outputs num_quantiles scalars; advantage head outputs
        # n_actions * num_quantiles, later reshaped to (A, N).
        self.adv = make_mlp([last], activation, out_dim=n_actions * self.num_quantiles)
        self.val = make_mlp([last], activation, out_dim=self.num_quantiles)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return quantile values Z(s,a,τ) with shape (B, A, N)."""
        # obs: (B, C, H, W) as uint8 or float
        if obs.dtype == torch.uint8:
            x = obs.float().div_(255.0)
        else:
            x = obs
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc_trunk(x)

        B = x.size(0)
        N = self.num_quantiles
        A = self.n_actions

        adv = self.adv(x).view(B, A, N)
        val = self.val(x).view(B, 1, N)
        # Dueling combination per quantile
        q = val + adv - adv.mean(dim=1, keepdim=True)
        return q
