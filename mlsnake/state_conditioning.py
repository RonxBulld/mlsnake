"""Pure helpers for state-conditioned CVaR and adaptive n-step logic."""

from __future__ import annotations

from typing import Any

import torch


def _infer_batch_size(
    *,
    batch_size: int | None,
    safe_mask: Any | None,
    hunger_ratio: Any | None,
) -> int:
    """Infer batch size from explicit input or safety metadata."""

    if batch_size is not None:
        return max(1, int(batch_size))
    if safe_mask is not None:
        mask = torch.as_tensor(safe_mask)
        if mask.ndim == 1:
            return 1
        if mask.ndim >= 2:
            return int(mask.shape[0])
    if hunger_ratio is not None:
        ratio = torch.as_tensor(hunger_ratio)
        if ratio.ndim == 0:
            return 1
        if ratio.numel() > 0:
            return int(ratio.reshape(-1).shape[0])
    return 1


def _coerce_safe_mask(
    safe_mask: Any,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Normalize safety metadata to a boolean ``(B, A)`` tensor."""

    mask = torch.as_tensor(safe_mask, dtype=torch.bool, device=device)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if mask.ndim != 2:
        raise ValueError(
            "safe_mask must have shape (A,) or (B, A), "
            f"got {tuple(mask.shape)}"
        )
    return mask


def _coerce_hunger_ratio(
    hunger_ratio: Any,
    *,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize hunger metadata to a float ``(B,)`` tensor."""

    ratio = torch.as_tensor(hunger_ratio, dtype=torch.float32, device=device).reshape(-1)
    if int(ratio.numel()) == 1 and int(batch_size) > 1:
        ratio = ratio.expand(int(batch_size))
    if int(ratio.numel()) != int(batch_size):
        raise ValueError(
            "hunger_ratio batch mismatch: "
            f"expected {batch_size}, got {int(ratio.numel())}"
        )
    return ratio.clamp_(0.0, 1.0)


def _state_risk_triggers(
    *,
    safe_mask: torch.Tensor,
    hunger_ratio: torch.Tensor,
    safe_action_threshold: int,
    hunger_trigger: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(closed, low_safe, hungry)`` masks for each state."""

    safe_count = safe_mask.to(dtype=torch.int64).sum(dim=1)
    low_safe_mask = safe_count <= int(safe_action_threshold)
    hunger_mask = hunger_ratio >= float(hunger_trigger)
    return low_safe_mask | hunger_mask, low_safe_mask, hunger_mask


def resolve_effective_cvar_alpha(
    *,
    default_alpha: float,
    use_state_conditional_cvar: bool,
    safe_mask: Any | None = None,
    hunger_ratio: Any | None = None,
    alpha_open: float = 1.0,
    alpha_closed: float = 1.0,
    safe_action_threshold: int = 0,
    hunger_trigger: float = 1.0,
    batch_size: int | None = None,
    state_meta_valid: Any | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Resolve one CVaR alpha per batch element from state metadata."""

    inferred_batch = _infer_batch_size(
        batch_size=batch_size,
        safe_mask=safe_mask,
        hunger_ratio=hunger_ratio,
    )
    target_device = device or (
        safe_mask.device if isinstance(safe_mask, torch.Tensor) else torch.device("cpu")
    )
    fallback = torch.full(
        (inferred_batch,),
        float(max(1e-3, min(1.0, default_alpha))),
        dtype=torch.float32,
        device=target_device,
    )
    if (not bool(use_state_conditional_cvar)) or safe_mask is None or hunger_ratio is None:
        return fallback

    safe_mask_t = _coerce_safe_mask(safe_mask, device=target_device)
    hunger_ratio_t = _coerce_hunger_ratio(
        hunger_ratio,
        batch_size=int(safe_mask_t.shape[0]),
        device=safe_mask_t.device,
    )
    closed_mask, _low_safe_mask, _hunger_mask = _state_risk_triggers(
        safe_mask=safe_mask_t,
        hunger_ratio=hunger_ratio_t,
        safe_action_threshold=int(safe_action_threshold),
        hunger_trigger=float(hunger_trigger),
    )
    effective = torch.where(
        closed_mask,
        torch.full_like(hunger_ratio_t, float(alpha_closed)),
        torch.full_like(hunger_ratio_t, float(alpha_open)),
    ).clamp_(1e-3, 1.0)

    if state_meta_valid is None:
        return effective

    valid = torch.as_tensor(
        state_meta_valid,
        dtype=torch.bool,
        device=safe_mask_t.device,
    ).reshape(-1)
    if int(valid.numel()) == 1 and int(safe_mask_t.shape[0]) > 1:
        valid = valid.expand(int(safe_mask_t.shape[0]))
    if int(valid.numel()) != int(safe_mask_t.shape[0]):
        raise ValueError(
            "state_meta_valid batch mismatch: "
            f"expected {int(safe_mask_t.shape[0])}, got {int(valid.numel())}"
        )
    return torch.where(valid, effective, fallback)


def summarize_state_conditional_cvar(
    *,
    effective_alpha: torch.Tensor,
    safe_mask: Any | None,
    hunger_ratio: Any | None,
    safe_action_threshold: int,
    hunger_trigger: float,
    state_meta_valid: Any | None = None,
) -> dict[str, float]:
    """Summarize state-conditioned CVaR trigger rates for logging."""

    alpha_t = torch.as_tensor(effective_alpha, dtype=torch.float32).reshape(-1)
    if safe_mask is None or hunger_ratio is None or int(alpha_t.numel()) <= 0:
        return {
            "state_cvar_alpha_mean": float(alpha_t.mean().item()) if int(alpha_t.numel()) > 0 else 0.0,
            "state_cvar_closed_rate": 0.0,
            "state_cvar_low_safe_rate": 0.0,
            "state_cvar_hunger_trigger_rate": 0.0,
        }

    safe_mask_t = _coerce_safe_mask(safe_mask, device=alpha_t.device)
    hunger_ratio_t = _coerce_hunger_ratio(
        hunger_ratio,
        batch_size=int(safe_mask_t.shape[0]),
        device=safe_mask_t.device,
    )
    closed_mask, low_safe_mask, hunger_mask = _state_risk_triggers(
        safe_mask=safe_mask_t,
        hunger_ratio=hunger_ratio_t,
        safe_action_threshold=int(safe_action_threshold),
        hunger_trigger=float(hunger_trigger),
    )
    if state_meta_valid is not None:
        valid = torch.as_tensor(
            state_meta_valid,
            dtype=torch.bool,
            device=alpha_t.device,
        ).reshape(-1)
        if int(valid.numel()) == 1 and int(alpha_t.numel()) > 1:
            valid = valid.expand(int(alpha_t.numel()))
        if int(valid.numel()) == int(alpha_t.numel()):
            closed_mask = closed_mask & valid
            low_safe_mask = low_safe_mask & valid
            hunger_mask = hunger_mask & valid

    return {
        "state_cvar_alpha_mean": float(alpha_t.mean().item()),
        "state_cvar_closed_rate": float(closed_mask.to(torch.float32).mean().item()),
        "state_cvar_low_safe_rate": float(low_safe_mask.to(torch.float32).mean().item()),
        "state_cvar_hunger_trigger_rate": float(hunger_mask.to(torch.float32).mean().item()),
    }


def qrdqn_cvar_values(
    dist: torch.Tensor,
    cvar_alpha: float | torch.Tensor,
    *,
    taus: torch.Tensor | None = None,
) -> torch.Tensor:
    """Aggregate ``(B, A, N)`` quantiles into scalar action values."""

    if dist.ndim != 3:
        raise ValueError(f"dist must have shape (B, A, N), got {tuple(dist.shape)}")

    batch_size, _n_actions, num_quantiles = (
        int(dist.shape[0]),
        int(dist.shape[1]),
        int(dist.shape[2]),
    )
    if taus is None:
        taus = torch.linspace(
            0.0 + 0.5 / float(num_quantiles),
            1.0 - 0.5 / float(num_quantiles),
            num_quantiles,
            device=dist.device,
            dtype=dist.dtype,
        )
    else:
        taus = torch.as_tensor(taus, device=dist.device, dtype=dist.dtype).reshape(-1)
        if int(taus.numel()) != num_quantiles:
            raise ValueError(
                "taus quantile mismatch: "
                f"expected {num_quantiles}, got {int(taus.numel())}"
            )

    if isinstance(cvar_alpha, torch.Tensor):
        alpha = cvar_alpha.to(device=dist.device, dtype=dist.dtype).reshape(-1)
    else:
        alpha = torch.full(
            (batch_size,),
            float(cvar_alpha),
            dtype=dist.dtype,
            device=dist.device,
        )
    if int(alpha.numel()) == 1 and batch_size > 1:
        alpha = alpha.expand(batch_size)
    if int(alpha.numel()) != batch_size:
        raise ValueError(
            "cvar_alpha batch mismatch: "
            f"expected {batch_size}, got {int(alpha.numel())}"
        )
    # Floor alpha at the smallest expressible quantile: below min_tau the
    # taus<=alpha mask is empty and the zero-row fallback would silently
    # return the risk-neutral mean instead of the intended conservative tail.
    alpha = alpha.clamp(min=float(taus.min().item()), max=1.0)
    if bool(torch.all(alpha >= 1.0)):
        return dist.mean(dim=-1)

    weights = (taus.view(1, -1) <= alpha.view(-1, 1)).to(dtype=dist.dtype)
    zero_rows = weights.sum(dim=1, keepdim=True) <= 0
    weights = torch.where(zero_rows, torch.ones_like(weights), weights)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return (dist * weights.view(batch_size, 1, num_quantiles)).sum(dim=-1)


def resolve_effective_n_step(
    *,
    default_n_step: int,
    use_adaptive_n_step: bool,
    safe_mask: Any | None = None,
    hunger_ratio: Any | None = None,
    adaptive_n_step_open: int = 1,
    adaptive_n_step_risk: int = 1,
    safe_action_threshold: int = 0,
    hunger_trigger: float = 1.0,
    batch_size: int | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Resolve one rollout horizon per batch element from state metadata."""

    inferred_batch = _infer_batch_size(
        batch_size=batch_size,
        safe_mask=safe_mask,
        hunger_ratio=hunger_ratio,
    )
    target_device = device or (
        safe_mask.device if isinstance(safe_mask, torch.Tensor) else torch.device("cpu")
    )
    fallback = torch.full(
        (inferred_batch,),
        int(max(1, default_n_step)),
        dtype=torch.int64,
        device=target_device,
    )
    if (not bool(use_adaptive_n_step)) or safe_mask is None or hunger_ratio is None:
        return fallback

    safe_mask_t = _coerce_safe_mask(safe_mask, device=target_device)
    hunger_ratio_t = _coerce_hunger_ratio(
        hunger_ratio,
        batch_size=int(safe_mask_t.shape[0]),
        device=safe_mask_t.device,
    )
    closed_mask, _low_safe_mask, _hunger_mask = _state_risk_triggers(
        safe_mask=safe_mask_t,
        hunger_ratio=hunger_ratio_t,
        safe_action_threshold=int(safe_action_threshold),
        hunger_trigger=float(hunger_trigger),
    )
    return torch.where(
        closed_mask,
        torch.full(
            (int(safe_mask_t.shape[0]),),
            int(max(1, adaptive_n_step_risk)),
            dtype=torch.int64,
            device=safe_mask_t.device,
        ),
        torch.full(
            (int(safe_mask_t.shape[0]),),
            int(max(1, adaptive_n_step_open)),
            dtype=torch.int64,
            device=safe_mask_t.device,
        ),
    )


def summarize_effective_n_step(
    effective_n: torch.Tensor,
    *,
    risk_n_step: int,
) -> dict[str, float]:
    """Summarize adaptive n-step choices for logging."""

    effective_n_t = torch.as_tensor(effective_n, dtype=torch.float32).reshape(-1)
    if int(effective_n_t.numel()) <= 0:
        return {
            "effective_n_mean": 0.0,
            "effective_n_risk_rate": 0.0,
        }
    risk_rate = (
        effective_n_t == float(int(max(1, risk_n_step)))
    ).to(torch.float32).mean()
    return {
        "effective_n_mean": float(effective_n_t.mean().item()),
        "effective_n_risk_rate": float(risk_rate.item()),
    }


__all__ = [
    "qrdqn_cvar_values",
    "resolve_effective_cvar_alpha",
    "resolve_effective_n_step",
    "summarize_effective_n_step",
    "summarize_state_conditional_cvar",
]
