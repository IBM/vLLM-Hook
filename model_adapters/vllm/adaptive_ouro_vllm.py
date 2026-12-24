"""Adaptive Ouro executor for vLLM, on the same protocol as AdaptiveRaven.

The loop matches Raven: attention runs on every row, the MLP runs only on
rows that are still active, and an exited row stays pinned to the latent it
exited with. Pinning is what recomputes that row's keys and values from the
frozen latent on every later layer the batch still runs.

Ouro stores a separate cache slot per pass. If every row exits before
``total_ut_steps``, the loop stops and the remaining slots would be empty.
Those slots are filled by projecting the frozen latent through each skipped
layer's input norm and K/V weights. Attention and the MLP are not run for
that fill. The exit latent is reused for every skipped layer, which is the
CALM state-propagation rule.

Prefill rows never exit. ``fixed_decode_steps`` stops decode rows at one
budget while prefill still runs every pass. The checkpoint gate produces
the Q-exit CDF stored as ``native_gate``. A policy that enables
``Readout.NATIVE_GATE`` exits when that CDF reaches its threshold.

Users reach this through ``HookLLM`` / ``vllm serve`` after
:func:`model_adapters.vllm.register_adaptive_ouro`. The architecture name is
``AdaptiveOuroForvLLM`` (not the checkpoint ``OuroForCausalLM``), so Ouro
checkpoints need ``hf_overrides["architectures"]``::

    from model_adapters.vllm import ADAPTIVE_OURO_ARCH, register_adaptive_ouro

    register_adaptive_ouro()
    HookLLM(
        model="ByteDance/Ouro-1.4B",
        trust_remote_code=True,
        enforce_eager=True,
        hf_overrides={
            "architectures": [ADAPTIVE_OURO_ARCH],
            "total_ut_steps": 4,
            "recurrent_depth": {
                "policy": {
                    "enabled": True,
                    "conditions": [{"readout": "native_gate", "threshold": 0.5}],
                },
            },
        },
    )
"""

from typing import Callable, NamedTuple, Optional

import torch
from torch import nn

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.sequence import IntermediateTensors
from vllm_hook_plugins.protocols.recurrent_policy import (  # pyright: ignore[reportMissingImports]
    Readout,
    RecurrentAdapterCapabilities,
)
from vllm_hook_plugins.protocols._recurrent_common import (
    LatentPrediction,
    resolve_fixed_decode_steps,
    get_allow_exit,
    apply_decode_exit_mask,
    compute_exit_record,
)
from vllm_hook_plugins.protocols.recurrent_step_controller import (  # pyright: ignore[reportMissingImports]
    RecurrentStepController,
)

from .original_ouro_vllm import OuroDecoderLayer, OuroForvLLM, OuroModel

OURO_RECURRENT_CAPABILITIES = RecurrentAdapterCapabilities(
    readouts=frozenset(
        {
            Readout.CONTRACTION,
            Readout.DISPLACEMENT,
            Readout.COSINE,
            Readout.ACCELERATION,
            Readout.ENTROPY,
            Readout.ENTROPY_DELTA,
            Readout.CONFIDENCE,
            Readout.MARGIN,
            Readout.TOP1_STABILITY,
            Readout.PREDICTIVE_KL,
            Readout.NATIVE_GATE,
        }
    )
)

def qexit_cdf(
    gate_logits: torch.Tensor,
    survival: torch.Tensor,
    *,
    is_last: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance Ouro Q-exit survival and return the CDF at this UT step.

    ``λ_t = sigmoid(gate)``. Non-final steps keep ``survival *= (1 - λ_t)``
    and ``CDF = 1 - survival``. The last step takes the leftover mass, so
    ``CDF = 1``.
    """
    lam = torch.sigmoid(gate_logits.reshape(-1).float())
    if lam.shape != survival.shape:
        raise ValueError(
            "gate rows must match Q-exit survival: "
            f"{tuple(lam.shape)} vs {tuple(survival.shape)}"
        )
    if is_last:
        return torch.ones_like(survival), survival
    survival = survival * (1.0 - lam)
    return 1.0 - survival, survival


class AdaptiveOuroDecoderLayer(OuroDecoderLayer):
    """Attention on every row. MLP on active rows only."""

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        current_ut: int,
        active: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        attn_in = self.input_layernorm(hidden_states)
        attn_out = self.self_attn(positions, attn_in, current_ut)
        hidden_states = residual + self.input_layernorm_2(attn_out)

        if active is None or bool(active.all()):
            residual = hidden_states
            mlp_out = self.post_attention_layernorm_2(
                self.mlp(self.post_attention_layernorm(hidden_states))
            )
            return residual + mlp_out

        rows = active.nonzero(as_tuple=True)[0]
        residual = hidden_states
        sliced = hidden_states.index_select(0, rows)
        mlp_out = self.post_attention_layernorm_2(
            self.mlp(self.post_attention_layernorm(sliced))
        )
        updated = residual.index_select(0, rows) + mlp_out
        return residual.index_copy(0, rows, updated)


class AdaptiveOuroModel(OuroModel):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self.start_layer != 0 or self.end_layer != len(self.layers):
            raise ValueError("Adaptive Ouro currently requires a single pipeline stage")
        self._compute_logits = None
        recur_dict = getattr(self.config, "recurrent_depth", None)
        self.controller = RecurrentStepController.from_config(
            self,
            recur_dict,
            capabilities=OURO_RECURRENT_CAPABILITIES,
        )
        max_steps = int(self.config.total_ut_steps)
        self.fixed_decode_steps = resolve_fixed_decode_steps(
            getattr(self.controller.cfg, "fixed_decode_steps", None),
            max_steps=max_steps,
            policy_enabled=self.controller.policy.enabled,
            cap_name="total_ut_steps",
        )
        self._exit_depth_samples: list[dict] = []
        self.last_exit_gate: Optional[torch.Tensor] = None
        self._gate_survival: Optional[torch.Tensor] = None
        for layer in self.layers:
            layer.__class__ = AdaptiveOuroDecoderLayer

    def bind_compute_logits(
        self,
        compute_logits: Callable[[torch.Tensor], Optional[torch.Tensor]],
    ) -> None:
        self._compute_logits = compute_logits

    def predict_from_latents(
        self,
        latents: torch.Tensor,
        row_mask: Optional[torch.Tensor] = None,
        **_unused: object,
    ) -> LatentPrediction:
        had_sequence_dim = latents.ndim == 3
        if had_sequence_dim:
            if latents.shape[1] != 1:
                raise ValueError(
                    "vLLM recurrent latents must have shape [T, 1, D]"
                )
            latents = latents.squeeze(1)
        if row_mask is not None:
            row_mask = row_mask.reshape(-1).to(dtype=torch.bool, device=latents.device)
            if row_mask.numel() != latents.shape[0]:
                raise ValueError(
                    "row_mask length must match latent rows: "
                    f"{row_mask.numel()} vs {latents.shape[0]}"
                )
            latents = latents[row_mask]
        if self._compute_logits is None:
            raise RuntimeError("compute_logits is not bound")
        logits = self._compute_logits(latents)
        if logits is None:
            raise RuntimeError("vLLM logits processor returned no logits")
        if logits.shape[0] != latents.shape[0]:
            raise RuntimeError(
                "predict_from_latents requires one logits row per latent; "
                f"got {logits.shape[0]} logits rows for {latents.shape[0]} latents"
            )
        hidden_states = latents
        if had_sequence_dim:
            logits = logits.unsqueeze(1)
            hidden_states = hidden_states.unsqueeze(1)
        return LatentPrediction(logits=logits, hidden_states=hidden_states)

    def reset_exit_depth_samples(self) -> None:
        self._exit_depth_samples.clear()

    def pop_exit_depth_samples(self) -> list[dict]:
        out = list(self._exit_depth_samples)
        self._exit_depth_samples.clear()
        return out

    def reset_trajectory_samples(self) -> None:
        self.controller.reset_trajectory_samples()

    def pop_trajectory_samples(self) -> list[dict]:
        return self.controller.pop_trajectory_samples()

    def _fill_skipped_kv(
        self,
        positions: torch.Tensor,
        frozen: torch.Tensor,
        start_ut: int,
    ) -> None:
        """Write K/V for passes the loop did not run, from the exit latent when token exited."""
        for current_ut in range(start_ut, self.total_ut_steps):
            for layer in self.layers:
                attn_in = layer.input_layernorm(frozen)
                layer.self_attn(positions, attn_in, current_ut)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            hidden_states = self.embed_input_ids(input_ids)
        else:
            hidden_states = inputs_embeds

        num_tokens = hidden_states.shape[0]
        active = self.controller.reset(num_tokens, hidden_states.device)
        allow_exit = get_allow_exit(num_tokens, hidden_states.device)
        self._gate_survival = torch.ones(
            num_tokens, dtype=torch.float32, device=hidden_states.device
        )

        steps_run = 0
        max_steps = int(self.total_ut_steps)
        n_layers = int(self.config.num_hidden_layers)
        mlp_token_steps = torch.zeros((), dtype=torch.long, device=hidden_states.device)

        for current_ut in range(max_steps):
            prev = hidden_states
            mlp_token_steps += active.sum()

            h = hidden_states
            for layer in self.layers:
                h_next = layer(positions, h, current_ut, active)
                h = torch.where(active.unsqueeze(-1), h_next, prev)

            h = self.norm(h)
            h = torch.where(active.unsqueeze(-1), h, prev)
            self.last_exit_gate = self.early_exit_gate(h)[0]
            assert self._gate_survival is not None
            native_gate, self._gate_survival = qexit_cdf(
                self.last_exit_gate,
                self._gate_survival,
                is_last=current_ut + 1 >= max_steps,
            )

            decision = self.controller.step(
                h,
                prev,
                current_ut,
                prediction_inputs={"native_gate": native_gate},
                phase_mask=allow_exit,
            )
            apply_decode_exit_mask(
                decision,
                allow_exit,
                step=current_ut,
                fixed_decode_steps=self.fixed_decode_steps,
            )
            hidden_states = self.controller.steer(h, decision)
            active = self.controller.apply(decision, current_ut)
            steps_run = current_ut + 1
            if not active.any():
                break

        # All tokens exited early, so cache slots for later layers lack certain tokens' K/V.
        if steps_run < max_steps:
            self._fill_skipped_kv(positions, hidden_states, steps_run)

        self._gate_survival = None
        self.last_exit_iteration = self.controller.exit_iteration
        self.last_nonconverging = self.controller.nonconverging
        self.last_active = self.controller.active
        self.last_recurrence_steps_run = steps_run
        exits = self.controller.exit_iteration
        if exits is not None:
            self._exit_depth_samples.append(
                compute_exit_record(
                    exits,
                    allow_exit,
                    mlp_token_steps,
                    num_tokens=num_tokens,
                    steps_run=steps_run,
                    max_steps=max_steps,
                    core_layers=n_layers,
                )
            )
        return hidden_states


class AdaptiveOuroForvLLM(OuroForvLLM):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.config = config
        self.vllm_config = vllm_config
        self.model = AdaptiveOuroModel(
            vllm_config=vllm_config,
            prefix="model" if prefix == "" else prefix,
        )
        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=vllm_config.quant_config,
            )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.model.bind_compute_logits(self.compute_logits)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def reset_exit_depth_samples(self) -> None:
        self.model.reset_exit_depth_samples()

    def pop_exit_depth_samples(self) -> list[dict]:
        return self.model.pop_exit_depth_samples()

    def reset_trajectory_samples(self) -> None:
        self.model.reset_trajectory_samples()

    def pop_trajectory_samples(self) -> list[dict]:
        return self.model.pop_trajectory_samples()