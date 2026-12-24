"""Shared lm-eval vLLM backend for adaptive recurrent-depth executors.

Family wrappers register an lm-eval model name and pass the OOT architecture,
register function, default checkpoint, and step-cap override key.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, List, Optional, Union

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_PLUGINS = _ROOT / "vllm_hook_plugins"
if str(_PLUGINS) not in sys.path:
    sys.path.insert(0, str(_PLUGINS))

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from lm_eval.models.vllm_causallms import VLLM

from vllm_hook_plugins.protocols.recurrent_config import adaptive_vllm_hf_overrides

eval_logger = logging.getLogger(__name__)


def _as_optional_int(v: Any) -> Optional[int]:
    if v is None or str(v).strip().lower() in {"", "none", "null"}:
        return None
    return int(v)


def _exit_stats_from_samples(
    records: List[dict],
    *,
    rho: float,
    num_steps_cap: Optional[int],
) -> dict:
    """Aggregate per-forward compute records into Pareto-ready statistics.

    ``mean_effective_r_decode`` is the primary cost axis: adaptive exit is
    decode-only, so prefill rows pinned at the cap would otherwise mask the
    savings. ``mean_effective_r`` keeps the legacy per-forward mean over all
    rows for comparison with older result files.
    """
    stats = {
        "n_forwards": len(records),
        "n_tokens": 0,
        "n_decode_tokens": 0,
        "mean_effective_r_decode": None,
        "min_effective_r_decode": None,
        "max_effective_r_decode": None,
        "mean_effective_r_token": None,
        "mean_effective_r": None,
        "min_effective_r": None,
        "max_effective_r": None,
        "attn_token_steps": 0,
        "mlp_token_steps": 0,
        "rho": rho,
        "num_steps_cap": num_steps_cap,
        "baseline": None,
    }
    if not records:
        return stats

    tokens = sum(int(r["n_tokens"]) for r in records)
    decode_tokens = sum(int(r["n_decode_tokens"]) for r in records)
    per_forward_means = [
        int(r["depth_sum"]) / int(r["n_tokens"]) for r in records if int(r["n_tokens"])
    ]
    decode_mins = [r["decode_min_depth"] for r in records if r["decode_min_depth"] is not None]
    decode_maxes = [r["decode_max_depth"] for r in records if r["decode_max_depth"] is not None]

    stats.update(
        {
            "n_tokens": tokens,
            "n_decode_tokens": decode_tokens,
            "attn_token_steps": sum(int(r["attn_token_steps"]) for r in records),
            "mlp_token_steps": sum(int(r["mlp_token_steps"]) for r in records),
        }
    )
    if decode_tokens:
        decode_depth_sum = sum(int(r["decode_depth_sum"]) for r in records)
        stats["mean_effective_r_decode"] = decode_depth_sum / decode_tokens
        stats["min_effective_r_decode"] = float(min(decode_mins))
        stats["max_effective_r_decode"] = float(max(decode_maxes))
    if tokens:
        stats["mean_effective_r_token"] = (
            sum(int(r["depth_sum"]) for r in records) / tokens
        )
    if per_forward_means:
        stats["mean_effective_r"] = sum(per_forward_means) / len(per_forward_means)
        stats["min_effective_r"] = min(per_forward_means)
        stats["max_effective_r"] = max(per_forward_means)
    return stats


class AdaptiveRecurrentVLLMLM(VLLM):
    """lm-eval ``VLLM`` subclass that loads one adaptive OOT executor.

    Subclasses set ``architecture``, ``register_fn``, ``step_key``,
    ``default_steps``, and ``default_pretrained``.
    """

    architecture: str = ""
    register_fn: Optional[Callable[[], None]] = None
    step_key: str = ""
    default_steps: int = 0
    default_pretrained: str = ""

    def __init__(
        self,
        pretrained: Optional[str] = None,
        rho: Union[float, str] = 0.0,
        min_steps: Union[int, str] = 1,
        num_steps: Union[int, str, None] = None,
        fixed_decode_steps: Union[int, str, None] = None,
        capture_trajectory: Union[bool, str] = False,
        compute_prediction_metrics: Union[bool, str] = False,
        policy: Optional[dict] = None,
        trust_remote_code: Union[bool, str] = True,
        enforce_eager: Union[bool, str] = True,
        gpu_memory_utilization: Union[float, str] = 0.85,
        dtype: str = "bfloat16",
        **kwargs,
    ) -> None:
        if not self.architecture or self.register_fn is None or not self.step_key:
            raise TypeError(
                f"{type(self).__name__} must set architecture, register_fn, and step_key"
            )
        self.register_fn()

        pretrained = pretrained or self.default_pretrained
        self._rho = float(rho)
        self._min_steps = int(min_steps)
        self._num_steps = _as_optional_int(num_steps)
        self._fixed_decode_steps = _as_optional_int(fixed_decode_steps)
        if self._fixed_decode_steps is not None and self._num_steps is None:
            raise ValueError("fixed_decode_steps requires num_steps (the prefill cap)")
        if (
            self._fixed_decode_steps is not None
            and self._num_steps is not None
            and self._fixed_decode_steps > self._num_steps
        ):
            raise ValueError("fixed_decode_steps cannot exceed num_steps")
        self._max_steps_runtime = self._num_steps
        self._capture_trajectory = capture_trajectory
        self._compute_prediction_metrics = compute_prediction_metrics
        self._policy = policy
        self.exit_depth_samples: List[dict] = []
        self.trajectory_samples: List[dict] = []

        kwargs.pop("baseline", None)
        kwargs.pop("slice_decode", None)
        kwargs.pop("device", None)

        extra_overrides = None
        if self._num_steps is not None:
            extra_overrides = {self.step_key: int(self._num_steps)}
        kwargs["hf_overrides"] = adaptive_vllm_hf_overrides(
            self.architecture,
            rho=self._rho,
            min_steps=self._min_steps,
            capture_trajectory=self._capture_trajectory,
            compute_prediction_metrics=self._compute_prediction_metrics,
            policy=self._policy,
            fixed_decode_steps=self._fixed_decode_steps,
            extra_overrides=extra_overrides,
            hf_overrides=kwargs.pop("hf_overrides", None),
        )
        kwargs["enforce_eager"] = enforce_eager if enforce_eager is not None else True
        kwargs["gpu_memory_utilization"] = float(gpu_memory_utilization)

        super().__init__(
            pretrained=pretrained,
            trust_remote_code=trust_remote_code if trust_remote_code is not None else True,
            dtype=dtype,
            **kwargs,
        )

        self._max_steps_runtime = int(
            getattr(self._config, self.step_key, self.default_steps) or self.default_steps
        ) if self._max_steps_runtime is None else self._max_steps_runtime

        eval_logger.info(
            "%s ready: arch=%s rho=%s min_steps=%s num_steps=%s "
            "fixed_decode_steps=%s %s=%s policy=%s",
            type(self).__name__,
            self.architecture,
            self._rho,
            self._min_steps,
            self._num_steps,
            self._fixed_decode_steps,
            self.step_key,
            self._max_steps_runtime,
            None
            if self._policy is None
            else [
                f"{c.get('readout')}={c.get('threshold')}"
                for c in self._policy.get("conditions") or ()
            ],
        )

    def reset_exit_stats(self) -> None:
        self.exit_depth_samples.clear()
        self.trajectory_samples.clear()
        try:
            self.model.apply_model(
                lambda m: (
                    m.reset_exit_depth_samples(),
                    m.reset_trajectory_samples(),
                )
                if (
                    hasattr(m, "reset_exit_depth_samples")
                    and hasattr(m, "reset_trajectory_samples")
                )
                else None
            )
        except Exception as e:  # noqa: BLE001 — best-effort across vLLM versions
            eval_logger.debug("reset_exit_stats apply_model failed: %s", e)

    def _harvest_exit_samples(self) -> None:
        try:
            harvested = self.model.apply_model(
                lambda m: m.pop_exit_depth_samples()
                if hasattr(m, "pop_exit_depth_samples")
                else []
            )
        except Exception as e:
            eval_logger.debug("harvest exit samples failed: %s", e)
            return
        if not harvested:
            return
        for part in harvested:
            if isinstance(part, list):
                self.exit_depth_samples.extend(part)

    def _harvest_trajectory_samples(self) -> None:
        if not self._capture_trajectory:
            return
        try:
            harvested = self.model.apply_model(
                lambda m: m.pop_trajectory_samples()
                if hasattr(m, "pop_trajectory_samples")
                else []
            )
        except Exception as e:
            eval_logger.debug("harvest trajectory samples failed: %s", e)
            return
        for part in harvested or []:
            if isinstance(part, list):
                self.trajectory_samples.extend(part)

    def take_trajectory_samples(self) -> List[dict]:
        """Return and clear harvested flat trajectory rows for parquet logging."""
        self._harvest_trajectory_samples()
        rows = list(self.trajectory_samples)
        self.trajectory_samples.clear()
        return rows

    def exit_stats(self) -> dict:
        self._harvest_exit_samples()
        stats = _exit_stats_from_samples(
            self.exit_depth_samples,
            rho=self._rho,
            num_steps_cap=self._max_steps_runtime,
        )
        stats["fixed_decode_steps"] = self._fixed_decode_steps
        if (
            stats["mean_effective_r"] is None
            and self._rho == 0.0
            and self._max_steps_runtime is not None
        ):
            depth = float(self._max_steps_runtime)
            for key in (
                "mean_effective_r",
                "min_effective_r",
                "max_effective_r",
                "mean_effective_r_token",
            ):
                stats[key] = depth
            decode_depth = float(self._fixed_decode_steps or self._max_steps_runtime)
            for key in (
                "mean_effective_r_decode",
                "min_effective_r_decode",
                "max_effective_r_decode",
            ):
                stats[key] = decode_depth
        return stats
