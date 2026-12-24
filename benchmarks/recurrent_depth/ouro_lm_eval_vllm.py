"""lm-eval vLLM backend for AdaptiveOuroForvLLM.

Registers ``adaptive_ouro_vllm``. Builds stock lm-eval ``VLLM`` with
``hf_overrides`` so the OOT executor + exit policy load under vLLM.

Requires GPU + ``vllm`` + ``lm_eval``. ``register_adaptive_ouro()`` runs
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

from adaptive_lm_eval_vllm import AdaptiveRecurrentVLLMLM
from model_adapters.vllm import ADAPTIVE_OURO_ARCH, register_adaptive_ouro


@register_model("adaptive_ouro_vllm")
class AdaptiveOuroVLLMLM(AdaptiveRecurrentVLLMLM):
    """lm-eval ``VLLM`` subclass that loads ``AdaptiveOuroForvLLM``.

    model_args (CLI strings ok)::

        pretrained=ByteDance/Ouro-1.4B
        policy={enabled, conditions: native_gate, ...}
        num_steps=4
        min_steps=1
        rho=0
        dtype=bfloat16
        gpu_memory_utilization=0.85
        max_model_len=4096
    """

    architecture = ADAPTIVE_OURO_ARCH
    register_fn = staticmethod(register_adaptive_ouro)
    step_key = "total_ut_steps"
    default_steps = 4
    default_pretrained = "ByteDance/Ouro-1.4B"
