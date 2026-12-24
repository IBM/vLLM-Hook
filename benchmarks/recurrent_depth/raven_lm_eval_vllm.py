"""lm-eval vLLM backend for AdaptiveRavenForvLLM (production / Hook path).

Registers ``adaptive_raven_vllm``. Builds stock lm-eval ``VLLM`` with
``hf_overrides`` so the OOT executor + calibrated exit policy load under vLLM.

Requires GPU + ``vllm`` + ``lm_eval``. ``register_adaptive_raven()`` runs
inside this module before ``LLM(...)``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_PLUGINS = _ROOT / "vllm_hook_plugins"
if str(_PLUGINS) not in sys.path:
    sys.path.insert(0, str(_PLUGINS))
_BENCH = Path(__file__).resolve().parent
if str(_BENCH) not in sys.path:
    sys.path.insert(0, str(_BENCH))

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from lm_eval.api.registry import register_model

from adaptive_lm_eval_vllm import (
    AdaptiveRecurrentVLLMLM,
    _as_optional_int,
    _exit_stats_from_samples,
)
from model_adapters.vllm import ADAPTIVE_RAVEN_ARCH, register_adaptive_raven

# Re-export helpers used by older result tooling.
__all__ = [
    "AdaptiveRavenVLLMLM",
    "_as_optional_int",
    "_exit_stats_from_samples",
]


@register_model("adaptive_raven_vllm")
class AdaptiveRavenVLLMLM(AdaptiveRecurrentVLLMLM):
    """lm-eval ``VLLM`` subclass that loads ``AdaptiveRavenForvLLM``.

    model_args (CLI strings ok)::

        pretrained=tomg-group-umd/huginn-0125
        policy={enabled, conditions: margin + top1_stability, ...}
        num_steps=32
        min_steps=2
        rho=0                 # legacy contraction; ignored when policy is set
        dtype=bfloat16
        gpu_memory_utilization=0.85
        max_model_len=4096
    """

    architecture = ADAPTIVE_RAVEN_ARCH
    register_fn = staticmethod(register_adaptive_raven)
    step_key = "mean_recurrence"
    default_steps = 32
    default_pretrained = "tomg-group-umd/huginn-0125"
