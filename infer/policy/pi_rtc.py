"""Inference-time RTC primitives from Physical Intelligence's public implementation."""

from __future__ import annotations

import math

import torch


def get_prefix_weights(
    start: int,
    end: int,
    total: int,
    schedule: str = "exp",
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return PI RTC overlap weights, matching the public JAX implementation."""
    if total <= 0:
        raise ValueError("total must be positive")
    if schedule not in {"linear", "exp", "ones", "zeros"}:
        raise ValueError(f"invalid RTC prefix attention schedule: {schedule!r}")
    start_value = min(max(0, int(start)), int(total))
    end_value = min(max(0, int(end)), int(total))
    start_value = min(start_value, end_value)
    positions = torch.arange(total, device=device, dtype=dtype)
    if schedule == "ones":
        weights = torch.ones(total, device=device, dtype=dtype)
    elif schedule == "zeros":
        weights = (positions < start_value).to(dtype=dtype)
    else:
        denominator = float(end_value - start_value + 1)
        weights = ((float(start_value - 1) - positions) / denominator + 1.0).clamp(0.0, 1.0)
        if schedule == "exp":
            weights = weights * torch.expm1(weights) / math.expm1(1.0)
    return torch.where(positions >= end_value, torch.zeros_like(weights), weights)


def pi_rtc_guidance_weight(t: torch.Tensor, max_guidance_weight: float = 5.0) -> torch.Tensor:
    """Compute the clipped PiGDM guidance coefficient used by PI RTC."""
    beta = float(max_guidance_weight)
    if beta <= 0:
        raise ValueError("max_guidance_weight must be positive")
    one_minus_t = 1.0 - t
    inv_r2 = (t.square() + one_minus_t.square()) / one_minus_t.square().clamp_min(1e-12)
    c = one_minus_t / t.clamp_min(1e-12)
    c = torch.nan_to_num(c, nan=beta, posinf=beta, neginf=0.0)
    return torch.minimum(c * inv_r2, torch.full_like(c, beta))


def apply_pi_rtc_velocity_correction(
    velocity: torch.Tensor,
    flow_state: torch.Tensor,
    terminal_action: torch.Tensor,
    previous_action_chunk: torch.Tensor,
    overlap_weights: torch.Tensor,
    t: torch.Tensor,
    *,
    max_guidance_weight: float = 5.0,
) -> torch.Tensor:
    """Apply PI's VJP/PiGDM correction to a latent or action-space velocity."""
    # Accumulate the D324 overlap error in fp32 even when the model runs under
    # bf16 autocast; the cast remains differentiable back to the flow state.
    terminal_for_vjp = terminal_action.float()
    error = (
        previous_action_chunk.float() - terminal_for_vjp
    ) * overlap_weights.float()
    correction = torch.autograd.grad(
        outputs=terminal_for_vjp,
        inputs=flow_state,
        grad_outputs=error,
        retain_graph=False,
        create_graph=False,
        allow_unused=False,
    )[0]
    guidance = pi_rtc_guidance_weight(t, max_guidance_weight)
    guidance = guidance.view(guidance.shape[0], *([1] * (velocity.ndim - 1)))
    return velocity + guidance * correction
