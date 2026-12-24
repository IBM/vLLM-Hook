"""Adaptive Raven executor for vLLM + the vLLM-Hook adaptive-exit protocol.

This subclasses the vendored ``RavenModel`` / ``RavenForvLLM`` (defined in
``model_adapters/vllm/original_raven_vllm.py``, left untouched) and adds per-token adaptive early
exit inside the recurrence loop via :class:`RecurrentStepController`.

Design:
    * The vendored executor gives us the vLLM-native forward graph: flattened
      ``[T, D]`` hidden states, vLLM ``Attention`` / linear layers, weight load.
    * The Hook protocol (worker -> analyzer -> ExitController), reused as-is,
      decides *when* each token exits. The controller is the single object the
      loop talks to and handles the ``[T, D]`` <-> ``[B, S]`` bridging.

Only ``RavenModel.forward`` and ``RavenDecoderLayer.forward`` (for the core
recurrent block, to skip the MLP on converged tokens) are overridden.
Everything else (weights, logits, attention, RoPE, cache) is inherited from the
reference implementation.

Users reach this through ``HookLLM`` / ``vllm serve`` after
:func:`model_adapters.vllm.register_adaptive_raven`. The architecture name is
``AdaptiveRavenForvLLM`` (not seal-rg ``RavenForCausalLM``), so Huginn
checkpoints need ``hf_overrides["architectures"]``::

    from model_adapters.vllm import ADAPTIVE_RAVEN_ARCH, register_adaptive_raven

    register_adaptive_raven()
    HookLLM(
        model="tomg-group-umd/huginn-0125",
        trust_remote_code=True,
        enforce_eager=True,
        hf_overrides={
            "architectures": [ADAPTIVE_RAVEN_ARCH],
            "recurrent_depth": {"rho": 0.02, "min_steps": 2},
        },
    )

``rho = 0`` (default) never exits, reproducing the fixed-depth model exactly.
"""

from typing import Callable, NamedTuple, Optional

import torch
from torch import nn
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.sequence import IntermediateTensors
from vllm_hook_plugins.protocols._recurrent_common import (  # pyright: ignore[reportMissingImports]
    LatentPrediction,
    apply_decode_exit_mask,
    compute_exit_record,
    get_allow_exit,
    resolve_fixed_decode_steps,
)
from vllm_hook_plugins.protocols.recurrent_policy import (  # pyright: ignore[reportMissingImports]
    Readout,
    RecurrentAdapterCapabilities,
)
from vllm_hook_plugins.protocols.recurrent_step_controller import RecurrentStepController  # pyright: ignore[reportMissingImports]

from .original_raven_vllm import RavenDecoderLayer, RavenForvLLM, RavenModel


RAVEN_RECURRENT_CAPABILITIES = RecurrentAdapterCapabilities(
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
        }
    )
)

class AdaptiveRavenDecoderLayer(RavenDecoderLayer):
    """``RavenDecoderLayer`` that runs the MLP on active tokens only.

    Attention runs on all tokens (every position's K/V must stay correct), but
    the MLP - the bulk of the per-token FLOPs - is computed only for rows still
    active in the recurrence and scattered back. Converged rows keep their
    post-attention value. When all rows are active (e.g. the exact-match
    ``rho = 0`` oracle) the fast path is bit-identical to the base layer.

    ``active`` is the flattened ``[T]`` bool mask supplied by the model loop.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        freqs_cis: torch.Tensor,
        active: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_output = self.self_attn(self.norm_1(hidden_states), freqs_cis)
        hidden_states = self.norm_2(attn_output + hidden_states)

        # Full MLP when all tokens are active
        if active is None or bool(active.all()):
            return self.norm_4(self.mlp(self.norm_3(hidden_states)) + hidden_states)

        active_tokens = active.nonzero(as_tuple=True)[0]
        h_sliced = hidden_states[active_tokens]
        mlp_final = self.norm_4(self.mlp(self.norm_3(h_sliced)) + h_sliced)
        return hidden_states.index_copy(0, active_tokens, mlp_final)


class AdaptiveRavenModel(RavenModel):
    """``RavenModel`` with per-token adaptive exit in the recurrent core."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._compute_logits: Optional[
            Callable[[torch.Tensor], Optional[torch.Tensor]]
        ] = None
        # ``recurrent_depth`` arrives via HookLLM / hf_overrides on the HF config.
        # Import strings for ``worker`` / ``analyzer`` are resolved here so they
        # instantiate inside the GPU worker process (instances cannot cross fork).
        recur_dict = getattr(self.config, "recurrent_depth", None)
        self.controller = RecurrentStepController.from_config(
            self,
            recur_dict,
            capabilities=RAVEN_RECURRENT_CAPABILITIES,
        )
        self.fixed_decode_steps = resolve_fixed_decode_steps(
            getattr(self.controller.cfg, "fixed_decode_steps", None),
            max_steps=int(self.config.mean_recurrence),
            policy_enabled=self.controller.policy.enabled,
            cap_name="mean_recurrence",
        )
        # Sidecar for lm-eval / Pareto: one compute record per forward.
        self._exit_depth_samples: list[dict] = []

        # Give the core recurrent-block layers the active-token MLP path. Class
        # reassignment swaps only ``forward`` (no new params / submodules), so
        # weights load unchanged and the vLLM Attention modules built by the
        # parent are reused as-is (no re-registration).
        core_start = self.config.n_layers_in_prelude
        for i in range(core_start, core_start + self.config.n_layers_in_recurrent_block):
            # Use subclassed decoder layer instead of the base class
            self.layers[i].__class__ = AdaptiveRavenDecoderLayer

    def bind_compute_logits(
        self,
        compute_logits: Callable[[torch.Tensor], Optional[torch.Tensor]],
    ) -> None:
        """Bind the outer vLLM head after it has been initialized."""
        self._compute_logits = compute_logits

    def hidden_from_latents(
        self,
        latents: torch.Tensor,
        freqs_cis: torch.Tensor,
    ) -> torch.Tensor:
        """Run Raven's norm/coda/norm tail on flattened ``[T, D]`` latents."""
        if latents.ndim != 2:
            raise ValueError(
                f"hidden_from_latents expects [T, D], got {tuple(latents.shape)}"
            )
        hidden_states = self.ln_f(latents)
        coda_start = (self.config.n_layers_in_prelude + self.config.n_layers_in_recurrent_block)
        for i in range(self.config.n_layers_in_coda):
            hidden_states = self.layers[coda_start + i](hidden_states, freqs_cis)
        return self.ln_f(hidden_states)

    def predict_from_latents(
        self,
        latents: torch.Tensor,
        *,
        freqs_cis: torch.Tensor,
        row_mask: Optional[torch.Tensor] = None,
    ) -> LatentPrediction:
        """Project an intermediate latent through Raven's exact vLLM tail.

        Coda attention always runs on the full packed batch. ``row_mask`` then
        selects the rows that receive the LM head, so mixed prefill/decode
        forwards can score decode tokens without projecting every prompt row.
        """
        had_sequence_dim = latents.ndim == 3
        if had_sequence_dim:
            if latents.shape[1] != 1:
                raise ValueError(
                    "vLLM recurrent latents must have shape [T, 1, D]"
                )
            latents = latents.squeeze(1)

        hidden_states = self.hidden_from_latents(latents, freqs_cis)
        if row_mask is not None:
            row_mask = row_mask.reshape(-1).to(dtype=torch.bool, device=hidden_states.device)
            if row_mask.numel() != hidden_states.shape[0]:
                raise ValueError(
                    "row_mask length must match latent rows: "
                    f"{row_mask.numel()} vs {hidden_states.shape[0]}"
                )
            hidden_states = hidden_states[row_mask]
        logits = self._compute_logits(hidden_states)  # pyright: ignore[reportOptionalCall]
        if logits is None:
            raise RuntimeError("vLLM logits processor returned no logits")
        if logits.shape[0] != hidden_states.shape[0]:
            raise RuntimeError(
                "predict_from_latents requires one logits row per latent; "
                f"got {logits.shape[0]} logits rows for "
                f"{hidden_states.shape[0]} latents"
            )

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

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Embeddings ([T, D] flattened across the whole batch under vLLM).
        if inputs_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        else:
            input_embeds = inputs_embeds
        if self.embed_scale != 1.0:
            input_embeds = input_embeds * self.embed_scale

        freqs_cis = self.freqs_cis.index_select(0, positions)  # type: ignore

        # Prelude (non-recurrent).
        for i in range(self.config.n_layers_in_prelude):
            input_embeds = self.layers[i](input_embeds, freqs_cis)

        # Recurrent state + per-token exit bookkeeping.
        hidden_states = self.initialize_state(input_embeds)
        num_tokens = hidden_states.shape[0]
        active = self.controller.reset(num_tokens, hidden_states.device)
        allow_exit = get_allow_exit(num_tokens, hidden_states.device)

        core_start = self.config.n_layers_in_prelude
        steps_run = 0
        max_steps = int(self.config.mean_recurrence)
        core_layers = int(self.config.n_layers_in_recurrent_block)
        # Token-steps that actually reach the MLP; accumulated on GPU so the
        # loop stays sync-free and one transfer reports the whole forward.
        mlp_token_steps = torch.zeros((), dtype=torch.long, device=hidden_states.device)

        for recurrent_step in range(max_steps):
            prev = hidden_states  # start-of-step state (not mutated in place)
            mlp_token_steps += active.sum()

            # Inject embeddings, then run the weight-tied core block. Each core
            # layer runs attention on all rows but the MLP on active rows only,
            # so converged tokens stop consuming the bulk of the compute. The
            # ``torch.where`` guards keep converged rows pinned to their
            # start-of-step latent (``prev``) before and after every sublayer,
            # so once a token exits it does not drift via the adapter injection
            # or attention.
            h, _ = self.adapter(torch.cat([hidden_states, input_embeds], dim=-1))
            h = torch.where(active.unsqueeze(-1), h, prev)
            for i in range(self.config.n_layers_in_recurrent_block):
                h_next = self.layers[core_start + i](h, freqs_cis, active)
                h = torch.where(active.unsqueeze(-1), h_next, prev)

            # vLLM-Hook protocol call at the end of the step.
            decision = self.controller.step(
                h,
                prev,
                recurrent_step,
                prediction_inputs={"freqs_cis": freqs_cis},
                phase_mask=allow_exit,
            )
            # Matched-prefill fixed baseline: prompt rows continue to the full
            # recurrence cap while decode rows stop at one constant budget.
            # This isolates decode allocation from prompt-processing depth.
            apply_decode_exit_mask(
                decision,
                allow_exit,
                step=recurrent_step,
                fixed_decode_steps=self.fixed_decode_steps,
            )
            hidden_states = self.controller.steer(h, decision)  # no-op in Stage 1
            active = self.controller.apply(decision, recurrent_step)
            steps_run = recurrent_step + 1

            if not active.any():
                break  # all tokens converged; skip remaining recurrence

        # Metric tensors are only needed across steps of this forward.
        self.controller.finish_forward()

        # Diagnostics for demos, benchmarks, etc. (flattened [T]; mirrors HF adapter fields).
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
                    core_layers=core_layers,
                )
            )

        return self.hidden_from_latents(hidden_states, freqs_cis)


class AdaptiveRavenForvLLM(RavenForvLLM):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.config = config
        self.vllm_config = vllm_config
        self.model = AdaptiveRavenModel(
            vllm_config=vllm_config,
            prefix="model" if prefix == "" else prefix,
        )
        if config.tie_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size, config.n_embd,
                quant_config=vllm_config.quant_config,
            )
        self.logits_processor = LogitsProcessor(config.vocab_size, config.vocab_size, 1.0)
        self.model.bind_compute_logits(self.compute_logits)

    def reset_exit_depth_samples(self) -> None:
        self.model.reset_exit_depth_samples()

    def pop_exit_depth_samples(self) -> list[dict]:
        return self.model.pop_exit_depth_samples()

    def reset_trajectory_samples(self) -> None:
        self.model.reset_trajectory_samples()

    def pop_trajectory_samples(self) -> list[dict]:
        return self.model.pop_trajectory_samples()
