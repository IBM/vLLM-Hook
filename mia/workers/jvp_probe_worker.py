"""J-lens probe worker (jvp_probe): eager hooks that perturb one layer and sum the last layer."""

from typing import TYPE_CHECKING, Any, Dict, List

import torch

from mia._profiler import PROF
from mia.core.runner import StepView, install_request_arg_stash, require_v2_runner, step_view
from mia.utils.lens.directions import unit_direction
from mia.workers._common import iter_matched_modules, match_layer

class JVPProbeWorker:
    """Mixin inject into vLLM's GPU worker via worker_extension_cls.
    
    Eager only: build the engine with ``enforce_eager=True`` and ``enable_prefix_caching=False``.
    Each request carries its job in ``extra_args["jvp"]``:

    - ``{"tag", "layer", "dir", "sign", "eps"}``: add ``sign * eps * u_hat`` to the residual
      after layer ``layer`` at every prompt position, then sum the last layer's
      ``hidden + residual`` over every position.
    - ``{"tag", "measure": [L, ...]}``: a clean pass recording the mean token norm at each L.

    Layers use ``capture_hs`` numbering (module index + 1), not steer's 0-based ``optimal_layer``,
    so a fitted J_L lines up with ``capture_hs`` layer L. Results come back through
    ``collective_rpc("jvp_fetch")``, not the probe/artifact delivery path: they feed an offline fit.
    """

    if TYPE_CHECKING:
        model_runner: Any

    _hooks_installed: bool = False
    _unmappable_warned: bool = False 
    _step: "StepView | None" = None

    def install_hooks(self):
        """Install jvp_probe hooks on the model's layers."""
        if self._hooks_installed:
            return 

        self._hooks_installed = True 
        runner = self.model_runner
        require_v2_runner(runner)

        from mia.core.runtime.tp_shard import refuse_pipeline_parallel, resolve_tp_coords
        refuse_pipeline_parallel(
            getattr(getattr(self, "parallel_config", None), "pipeline_parallel_size", 1),
            "jvp_probe install_hooks")

        _rank, tp_size = resolve_tp_coords(self)
        if tp_size != 1:
            raise RuntimeError("jvp_probe needs tensor_parallel_size=1")
        stash = install_request_arg_stash(runner)
        self._step = None

        original_prepare = runner.prepare_inputs 

        def prepare_inputs(*args, **kwargs):
            input_batch = original_prepare(*args, **kwargs)
            self._step = step_view(runner, input_batch, stash)
            return input_batch 

        runner.prepare_inputs = prepare_inputs 
        self._install_hooks()

    def dump_profiler(self) -> "str | None":
        """Dump this worker's profiler snapshot to MIA_PROFILE_DIR; return the path or None."""
        return PROF.dump(role="worker-rpc")

    def jvp_fetch(self, clear:bool = True) -> Dict[str, Dict]:
        """Results by tag: ``sum`` (d,) fp64 CPU, ``rows``, and ``norm`` {L: mean} for clean passes."""
        out = {}
        for tag, r in self._results.items():
            item = {"rows": r["rows"]}
            if "sum" in r:
                item["sum"] = r["sum"].cpu().tolist()
            if "norm_sum" in r:
                item["norm"] = {L: s / max(r["norm_rows"][L], 1) for L, s in r["norm_sum"].items()}
            out[tag] = item
        if clear:
            self._results = {}
        return out

    def jvp_reset(self) -> None: 
        """Drop all results  and cached directions"""
        self._results = {}
        self._dir_cache = {}

    def _install_hooks(self):
        model = getattr(self.model_runner, "model", None)
        if model is None:
            print("no model; skip hooks" )
            return 

        cfg = model.config 
        text_cfg = getattr(cfg, "text_config", cfg)
        self._d = int(text_cfg.hidden_size)
        self._n_layers = int(text_cfg.num_hidden_layers)
        self._dir_cache: Dict[str, torch.Tensor] = {}
        self._results: Dict[str, Dict] = {}

        self._hooks = []
        matched = []
        for name, module, layer_num in iter_matched_modules(model, match_layer):
            hook = module.register_forward_hook(
                lambda m, i, o, ln=layer_num + 1: self._jvp_hook(o, ln))
            self._hooks.append(hook)
            matched.append(name)

        print(f"Installed {len(self._hooks)} jvp_probe hooks on layers: {matched}") 

    def _entries(self, step: StepView, n_rows: int) -> List[tuple]:
        """``(start, end, spec)`` for every prefill request in this step that carries a jvp job."""
        qsl = step.query_start_loc_np
        mapped = int(qsl[step.num_reqs]) if len(qsl) > step.num_reqs else None
        if mapped is None or mapped > n_rows:
            if not self._unmappable_warned:
                self._unmappable_warned = True
                print(f"[jvp_probe] the step maps {mapped} rows but the tensor has {n_rows}; "
                      "probing nothing for this forward (logged once)", flush=True)
            return []
        out = []
        for i in range(step.num_reqs):
            spec = (step.extra_args_for(i) or {}).get("jvp")
            if spec is None or not bool(step.is_prefilling_np[i]):
                continue
            out.append((int(qsl[i]), int(qsl[i + 1]), spec))
        return out

    def _direction(self, spec: Dict, device, dtype) -> torch.Tensor:
        key = repr(sorted(spec.items()))
        u = self._dir_cache.get(key)
        if u is None:
            u_hat, _ = unit_direction(spec, self._d)
            u = u_hat.to(device=device, dtype=dtype)
            self._dir_cache[key] = u
        return u

    def _jvp_hook(self, output, this_layer: int):
        step = self._step
        if step is None:
            return output
        if isinstance(output, tuple):
            hidden, residual = output[0], output[1]
        else:
            hidden, residual = output, None
        entries = self._entries(step, int(hidden.shape[0]))
        if not entries:
            return output

        PROF.incr("jvp.fire")
        with PROF.timed("jvp.apply", tier=2):
            stream = None
            delta = None
            for start, end, spec in entries:
                r = self._results.setdefault(spec["tag"], {"rows": 0})

                if "measure" in spec and this_layer in spec["measure"]:
                    if stream is None:
                        stream = hidden if residual is None else hidden + residual
                    norms = stream[start:end].float().norm(dim=-1)
                    r.setdefault("norm_sum", {}).setdefault(this_layer, 0.0)
                    r.setdefault("norm_rows", {}).setdefault(this_layer, 0)
                    r["norm_sum"][this_layer] += float(norms.sum())
                    r["norm_rows"][this_layer] += end - start

                if spec.get("layer") == this_layer:
                    target = residual if residual is not None else hidden
                    if delta is None:
                        delta = torch.zeros_like(target)
                    u = self._direction(spec["dir"], target.device, target.dtype)
                    delta[start:end] += float(spec["sign"]) * float(spec["eps"]) * u

                if this_layer == self._n_layers and "layer" in spec:
                    if stream is None:
                        stream = hidden if residual is None else hidden + residual
                    s = stream[start:end].double().sum(0)    
                    r["sum"] = s if "sum" not in r else r["sum"] + s
                    r["rows"] += end - start

            if this_layer == self._n_layers:
                for start, end, spec in entries:
                    if "measure" in spec and "layer" not in spec:
                        self._results[spec["tag"]]["rows"] += end - start

        if delta is None:
            return output
        if residual is not None:
            return (hidden, residual + delta) + tuple(output[2:])
        if isinstance(output, tuple):
            return (hidden + delta,) + tuple(output[1:])
        return hidden + delta