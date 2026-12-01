"""Lens analyzer: logit-lens and J-lens readouts of captured hidden states."""

from __future__ import annotations
from typing import Dict, List, Optional

import torch 

from mia._profiler import PROF
from mia.analyzers.hidden_states_analyzer import _real_rows
from mia.artifacts import load_and_merge_hs_cache, unpack_hidden_states
from mia.utils.lens.jlens import load_jlens
from mia.utils.lens.weights import Unembed, load_unembed

class LensAnalyzer:
    """Top-k tokens per captured layer: ``W_U rms_norm(h)`` (logit) or ``W_U rms_norm(J h)`` (J-lens)."""

    def __init__(self, hook_dir: str, layer_to_heads: Dict[int, list]):
        """``hook_dir`` holds the disk runs; ``layer_to_heads`` is unused."""
        self.hook_dir = hook_dir
        self._unembed: Optional[Unembed] = None
        self._unembed_key: Optional[tuple] = None
        self._jlens: Optional[Dict[int, torch.Tensor]] = None
        self._jlens_key: Optional[tuple] = None

    def _ensure_unembed(self, model: str, download_dir: Optional[str], device: str) -> Unembed:
        key = (model, download_dir, device)
        if self._unembed is None or self._unembed_key != key:
            self._unembed = load_unembed(model, download_dir, device=device)
            self._unembed_key = key
        return self._unembed

    def _ensure_jlens(self, path: str, device: str) -> Dict[int, torch.Tensor]:
        key = (path, device)
        if self._jlens is None or self._jlens_key != key:
            self._jlens, _meta = load_jlens(path, device=device)
            self._jlens_key = key
        return self._jlens

    @staticmethod
    def _rows(entry: Dict) -> torch.Tensor:
        """Every real row of one layer entry as ``(T, d)``: passes concatenated, padding dropped."""
        tensors = unpack_hidden_states(entry)
        lens = _real_rows(entry, entry["hidden_states"])
        rows: List[torch.Tensor] = []
        for t, n in zip(tensors, lens):
            if t is None: 
                continue
            t = t.unsqueeze(0) if t.dim() == 1 else t
            rows.append(t[:n or None])
        return torch.cat(rows).float()

    def analyze(
            self,
            analyzer_spec: Optional[Dict] = None,
            run_id: Optional[str] = None,
            probes: Optional[Dict] = None,
    ) -> Dict: 
        """``{"lens", "layers": {L: {module, token_ids, logprobs[, tokens]}}}``.

        Spec: ``model`` (required, the served model, for W_U and the final norm), ``lens``
        (``logit`` default or ``jacobian``), ``jlens_path`` (for ``jacobian``), ``k`` (10),
        ``positions`` (``last`` default or ``all``), ``layers`` (optional filter), ``device``
        (``cpu``), ``download_dir``, ``tokenizer`` (optional, adds decoded ``tokens``).
        """

        spec = analyzer_spec or {}
        model = spec.get("model")
        if not model:
            raise ValueError("LensAnalyzer requires analyzer_spec={'model': ...}")
        lens = spec.get("lens", "logit")
        if lens not in ("logit", "jacobian"):
            raise ValueError(f"lens must be 'logit' or 'jacobian', got {lens!r}")
        k = int(spec.get("k", 10))
        positions = spec.get("positions", "last")
        device = spec.get("device", "cpu")
        tok = spec.get("tokenizer")
        only = {int(x) for x in spec["layers"]} if spec.get("layers") else None

        if probes is not None:
            hs_cache = probes["hs_cache"]
        else:
            if run_id is None:
                raise ValueError("LensAnalyzer.analyze: pass either probes= or run_id=.")
            cache = load_and_merge_hs_cache(self.hook_dir, run_id)
            hs_cache = cache["hs_cache"]

        U = self._ensure_unembed(model, spec.get("download_dir"), device)
        J: Dict[int, torch.Tensor] = {}
        if lens == "jacobian":
            jlens_path = spec.get("jlens_path")
            if not jlens_path:
                raise ValueError("LensAnalyzer lens='jacobian' requires analyzer_spec['jlens_path']")
            J = self._ensure_jlens(jlens_path, device)

        with PROF.timed("analyzer.kernel"):
            result = {}
            for module_name, entry in hs_cache.items():
                L = int(entry["layer_num"])
                if only is not None and L not in only:
                    continue
                h = self._rows(entry).to(device)
                if h.shape[-1] != U.hidden_size:
                    raise ValueError(
                        f"{module_name}: width {h.shape[-1]} != hidden_size {U.hidden_size}; "
                        "the lens reads decoder-layer outputs, not hs_target='mlp'")
                if positions == "last":
                    h = h[-1:]
                if lens == "jacobian" and L != U.num_layers:
                    if L not in J:
                        raise RuntimeError(
                            f"No J for layer {L} in {spec['jlens_path']} (fitted: {sorted(J)}). "
                            f"Pass analyzer_spec['layers'] to read only fitted layers, or refit.")
                    h = h @ J[L].float().T                 # J h first; never build W_U J (V x d)
                logp = torch.log_softmax(U.logits(h), dim=-1)
                top = logp.topk(k, dim=-1)
                item = {"module": module_name, "token_ids": top.indices.cpu(),
                        "logprobs": top.values.cpu()}
                if tok is not None:
                    item["tokens"] = [[tok.decode([int(i)]) for i in row]
                                      for row in top.indices.tolist()]
                result[L] = item

        return {"lens": lens, "layers": dict(sorted(result.items()))}