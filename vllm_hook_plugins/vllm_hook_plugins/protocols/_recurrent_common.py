"""Internal helpers shared by recurrent-depth vLLM adapters.

These functions are protocol machinery for family executors. They are not part
of the public Hook API.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch

from vllm_hook_plugins.protocols.exit_controller import AnalyzerDecision

class LatentPrediction(NamedTuple):
    """vLLM adapter model output projected from an intermediate recurrent latent."""

    logits: torch.Tensor
    hidden_states: torch.Tensor

def resolve_fixed_decode_steps(
    raw: Optional[int],
    *,
    max_steps: int,
    policy_enabled: bool,
    cap_name: str,
) -> Optional[int]:
    """Validate the matched-prefill decode budget against the family cap."""
    if raw is None:
        return None
    steps = int(raw)
    if steps < 1:
        raise ValueError("fixed_decode_steps must be at least 1")
    if steps > max_steps:
        raise ValueError(
            f"fixed_decode_steps cannot exceed {cap_name} ({steps} > {max_steps})"
        )
    if policy_enabled:
        raise ValueError(
            "fixed_decode_steps is a fixed baseline and cannot be "
            "combined with an adaptive exit policy"
        )
    return steps


def get_allow_exit(num_tokens: int, device: torch.device) -> torch.Tensor:
    """Return an exact per-row decode mask, with conservative fallbacks."""
    from vllm.forward_context import get_forward_context
    from vllm_hook_plugins.workers._common import get_query_metadata

    allow_exit = torch.zeros(num_tokens, dtype=torch.bool, device=device)
    try:
        forward_context = get_forward_context()
    except AssertionError:
        return allow_exit
    attn_metadata = getattr(forward_context, "attn_metadata", None)
    if attn_metadata is None:
        return allow_exit

    qsl, _ = get_query_metadata(attn_metadata)
    if qsl is None:
        return allow_exit

    # Current vLLM metadata marks chunked-prefill requests explicitly. Walk
    # hybrid-attention dictionaries to find the same field when present.
    metadata_entries = (
        attn_metadata.values() if isinstance(attn_metadata, dict) else (attn_metadata,)
    )
    is_prefilling = None
    for entry in metadata_entries:
        is_prefilling = getattr(entry, "is_prefilling", None)
        if is_prefilling is not None:
            break

    boundaries = [int(value) for value in qsl.detach().cpu().tolist()]
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] > num_tokens
        or any(left > right for left, right in zip(boundaries, boundaries[1:]))
    ):
        return allow_exit

    prefill_flags = None
    if is_prefilling is not None:
        prefill_flags = [
            bool(value) for value in is_prefilling.detach().cpu().tolist()
        ]
        if len(prefill_flags) != len(boundaries) - 1:
            return allow_exit

    for i, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
        # Older metadata has no explicit phase flag. A multi-token query is
        # definitely prefill; a one-token query is treated as decode.
        is_prefill = (
            prefill_flags[i] if prefill_flags is not None else end - start > 1
        )
        if not is_prefill:
            allow_exit[start:end] = True
    return allow_exit


def apply_decode_exit_mask(
    decision: AnalyzerDecision,
    allow_exit: torch.Tensor,
    *,
    step: int,
    fixed_decode_steps: Optional[int],
) -> None:
    """Force decode exits at the fixed budget and keep prefill rows running."""
    if fixed_decode_steps is not None and step + 1 >= fixed_decode_steps:
        decision.exit_mask |= allow_exit.unsqueeze(1)
    decision.exit_mask &= allow_exit.unsqueeze(1)


def compute_exit_record(
    exit_iteration: torch.Tensor,
    allow_exit: torch.Tensor,
    mlp_token_steps: torch.Tensor,
    *,
    num_tokens: int,
    steps_run: int,
    max_steps: int,
    core_layers: int,
) -> dict:
    """Summarize one forward's recurrence cost, keeping decode rows separate.

    Prefill rows can never exit, so mixing them into a single mean hides the
    real decode-time savings. Everything is reduced on GPU and moved in one
    transfer.
    """
    depths = exit_iteration.to(dtype=torch.long)
    depths = torch.where(depths < 0, torch.full_like(depths, max_steps - 1), depths) + 1
    decode = allow_exit.to(dtype=torch.bool)
    sentinel_high = torch.where(decode, depths, torch.full_like(depths, max_steps))
    sentinel_low = torch.where(decode, depths, torch.zeros_like(depths))
    reduced = torch.stack(
        [
            depths.sum(),
            (depths * decode.to(dtype=depths.dtype)).sum(),
            decode.sum(),
            mlp_token_steps.to(dtype=depths.dtype),
            sentinel_high.min(),
            sentinel_low.max(),
        ]
    ).tolist()
    depth_sum, decode_depth_sum, n_decode, mlp_steps, decode_min, decode_max = reduced
    return {
        "n_tokens": int(num_tokens),
        "n_decode_tokens": int(n_decode),
        "steps_run": int(steps_run),
        "max_steps": int(max_steps),
        "depth_sum": int(depth_sum),
        "decode_depth_sum": int(decode_depth_sum),
        "decode_min_depth": int(decode_min) if n_decode else None,
        "decode_max_depth": int(decode_max) if n_decode else None,
        # Attention always runs on every row; only the MLP is skipped.
        "attn_token_steps": int(num_tokens) * int(steps_run) * core_layers,
        "mlp_token_steps": int(mlp_steps) * core_layers,
    }
