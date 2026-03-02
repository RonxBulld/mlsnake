"""NoisyNet linear layer utilities."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """Factorized Gaussian NoisyNet linear layer (Fortunato et al., 2018)."""

    def __init__(self, in_features: int, out_features: int, std_init: float = 0.5, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.std_init = float(std_init)

        # Learnable parameters: mu and sigma for weights/bias.
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_features))
            self.bias_sigma = nn.Parameter(torch.empty(out_features))
        else:
            self.bias_mu = None
            self.bias_sigma = None

        # Non-trainable noise buffers (resampled on explicit reset).
        self.register_buffer("weight_epsilon", torch.empty(out_features, in_features))
        self.register_buffer("bias_epsilon", torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self) -> None:
        # Standard NoisyNet init: mu ~ U(-1/sqrt(in), 1/sqrt(in)), sigma = std_init/sqrt(in)
        mu_range = 1.0 / float(self.in_features) ** 0.5
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init * mu_range)
        if self.bias_mu is not None:
            self.bias_mu.data.uniform_(-mu_range, mu_range)
            self.bias_sigma.data.fill_(self.std_init * mu_range)

    @staticmethod
    def _scale_noise(x: torch.Tensor) -> torch.Tensor:
        # f(eps) = sign(eps) * sqrt(|eps|) (factorized Gaussian noise)
        return x.sign() * x.abs().sqrt()

    def reset_noise(self) -> None:
        eps_in = self._scale_noise(torch.randn(self.in_features, device=self.weight_mu.device))
        eps_out = self._scale_noise(torch.randn(self.out_features, device=self.weight_mu.device))
        self.weight_epsilon.copy_(eps_out.outer(eps_in))
        self.bias_epsilon.copy_(eps_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # Important: do NOT resample noise inside forward(); the caller controls reset cadence.
            w = self.weight_mu + self.weight_sigma * self.weight_epsilon
            if self.bias_mu is not None:
                b = self.bias_mu + self.bias_sigma * self.bias_epsilon
            else:
                b = None
            return F.linear(x, w, b)
        # Eval: deterministic (mu only)
        return F.linear(x, self.weight_mu, self.bias_mu)
