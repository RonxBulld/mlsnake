import torch

from mlsnake.models import DuelingQRDQN, NoisyLinear


def test_noisy_linear_allows_multiple_forwards_before_backward() -> None:
    """Regression: NoisyNet buffers must not be mutated between forward and backward.

    The agent can do multiple forward passes on the same network before calling backward()
    (e.g., q(s) and q(s') for Double-DQN targets). If NoisyLinear resamples noise inside
    forward(), PyTorch can raise an in-place modification error on saved tensors.
    """

    torch.manual_seed(0)
    layer = NoisyLinear(in_features=8, out_features=51, std_init=0.5)
    layer.train()

    # Agent-style: sample noise once, then keep it fixed until the optimizer step finishes.
    layer.reset_noise()

    x = torch.randn(4, 8)
    out = layer(x).mean()
    with torch.no_grad():
        _ = layer(x)  # second forward should not mutate saved tensors

    out.backward()
    assert layer.weight_mu.grad is not None


def test_dueling_qrdqn_reset_noise_is_backward_safe() -> None:
    """Integration-level check for the common QR-DQN noisy head shape (num_quantiles==51)."""

    torch.manual_seed(0)
    model = DuelingQRDQN(
        in_shape=(4, 10, 10),
        n_actions=3,
        num_quantiles=51,
        filters=(8, 16, 16),
        fc_hidden=(32,),
        activation="relu",
        use_noisy=True,
        noisy_std_init=0.5,
    )
    model.train()
    model.reset_noise()

    obs = torch.randint(0, 256, (2, 4, 10, 10), dtype=torch.uint8)
    next_obs = torch.randint(0, 256, (2, 4, 10, 10), dtype=torch.uint8)

    dist = model(obs)  # (B, A, N) with grad
    with torch.no_grad():
        _ = model(next_obs)  # second forward before backward()

    dist.mean().backward()
    assert any(p.grad is not None for p in model.parameters())

