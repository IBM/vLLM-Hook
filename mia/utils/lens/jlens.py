"""
Forward only J-Lens fit. 
        J_l = E_{x, t <= t'}[ d h_N^{t'} / d h_l^t ]
Add eps*u_hat to h_l at EVERY position, sum h_N over every position t'. Causality gives
    (S(+eps) - S(-eps)) / (2 eps) = sum_{t <= t'} J(t', t) u_hat + O(eps^2)
Divide by T(T+1)/2 pairs -> mean over pairs of J u_hat. Average over prompts -> J_l.
"""

from __future__ import annotations 

import json
import time 
from typing import Callable, Dict, Iterable, List, Optional, Sequence 

import torch 
from mia.utils.lens.directions import gauss_seed, unit_direction 

NORMALIZATION = "mean over causal pairs (t <= t') and prompts" 

def pair_count(T: int) -> int: 
    return T * (T + 1) // 2

def jvp_from_sums(s_plus: torch.Tensor, s_minus: torch.Tensor, eps: float, T: int) -> torch.Tensor: 
    """Mean over causal pairs of J(t', t) u_hat, from the two position-summed final residuals."""
    s_plus = torch.as_tensor(s_plus, dtype=torch.float64)
    s_minus = torch.as_tensor(s_minus, dtype=torch.float64)
    return (s_plus - s_minus) / (2.0 * eps) / pair_count(T)


class JLensAccumulator: 
    """Running estimate of J_l per layer from (direction, J u_hat) samples""" 

    def __init__(self, layers: Iterable[int], d: int):
        self.d = d
        self.J = {L: torch.zeros(d, d, dtype=torch.float64) for L in layers}
        self.col_n = {L: torch.zeros(d, dtype=torch.float64) for L in layers}
        self.n = {L: 0 for L in layers}
        self.kind: Dict[int, str] = {}

    def add(self, layer: int, spec: Dict, ju_hat: torch.Tensor) -> None: 
        kind = spec["kind"] 
        if self.kind.setdefault(layer, kind) != kind: 
            raise ValueError(f"layer {layer}: cannot mix basis and gauss samples")
        u_hat, norm = unit_direction(spec, self.d) 
        ju_hat = ju_hat.double().cpu()
        if kind == "basis": 
            i = int(spec["i"])
            self.J[layer][:, i] += ju_hat 
            self.col_n[layer][i] += 1 
        else: 
            self.J[layer] += (norm ** 2) * torch.outer(ju_hat, u_hat)
            self.n[layer] += 1 

    def result(self) -> Dict[int, torch.Tensor]: 
        out = {}
        for L, J in self.J.items():
            if self.kind.get(L) == "basis":
                if (self.col_n[L] == 0).any(): 
                    raise ValueError(f"layer {L}: {int((self.col_n[L] == 0).sum())} columns have no samples ") 
                out[L] = J / self.col_n[L].unsqueeze(0) 
            elif self.n[L]: 
                out[L] = J / self.n[L]
            else: 
                raise ValueError(f"layer {L}: no samples") 
        return out 

def save_jlens(path: str, J: Dict[int, torch.Tensor], meta: Dict) -> None:
    from safetensors.torch import save_file
    tensors = {f"layer.{L}": J[L].float().contiguous() for L in sorted(J)}
    save_file(tensors, path, metadata={"mia_jlens": json.dumps(meta)})


def load_jlens(path: str, device: str = "cpu"):
    from safetensors import safe_open
    J = {}
    with safe_open(path, "pt", device=device) as f:
        meta = json.loads((f.metadata() or {}).get("mia_jlens", "{}"))
        for k in f.keys():
            J[int(k.split(".", 1)[1])] = f.get_tensor(k)
    return J, meta


def _engine(llm):
    return getattr(llm, "llm", llm)

def _run(engine, items: List[tuple]) -> Dict[str, dict]: 
    """One token per (token_ids, jvp_spec); return the worker's result by tag."""
    from vllm import SamplingParams
    prompts = [{"prompt_token_ids": ids} for ids, _ in items] 
    params = [SamplingParams(max_tokens=1, temperature=0.0, extra_args={"jvp": spec}) for _, spec in items] 

    engine.generate(prompts, params, use_tqdm=False) 
    got = {}
    for part in engine.collective_rpc("jvp_fetch"): 
        got.update(part or {})
    return got 

def fit_jlens(llm, prompts: Sequence[str], layers: Sequence[int], *, mode:str = "basis",
              n_dirs: Optional[int] = None, eps_rel: float = 1e-3, seed: int = 0,
              max_batch: int = 512, out_path: Optional[str] = None,
              log: Callable[[str], None] = print) -> Dict[int, torch.Tensor]:

    """Engine: worker_name="jvp_probe", enforce_eager=True, enable_prefix_caching=False."""

    engine = _engine(llm) 
    cfg = engine.llm_engine.model_config.hf_text_config 
    d, N = int(cfg.hidden_size), int(cfg.num_hidden_layers) 
    layers = sorted({int(L) for L in layers}) 
    if not layers or layers[0] < 1 or layers[-1] >= N: 
        raise ValueError(f"layers must lie in [1, {N - 1}]; J_{N} is the identity")
    if mode == "basis":
        n_dirs = d 
    elif mode != "gauss" or not n_dirs:
        raise ValueError("mode must be 'basis', or 'gauss' with n_dirs > 0")

    engine.collective_rpc("install_hooks")
    engine.collective_rpc("jvp_reset")
    tok = engine.get_tokenizer()
    ids = [tok.encode(p) for p in prompts]

    meas = _run(engine, [(ids[p], {"tag": f"m{p}", "measure": layers}) for p in range(len(ids))])
    norms = {p: {int(L): float(v) for L, v in meas[f"m{p}"]["norm"].items()} for p in range(len(ids))}
    eps = {(p, L): eps_rel * norms[p][L] for p in range(len(ids)) for L in layers}

    acc = JLensAccumulator(layers, d)
    t0 = time.time()
    for L in layers:
        jobs = []
        for p in range(len(ids)): 
            for k in range(n_dirs): 
                spec = ({"kind": "basis", "i": k} if mode == "basis" else {"kind": "gauss", "seed": gauss_seed(seed, p, L, k)})
                jobs.append((p, k, spec))

        per_call = max(1, max_batch // 2) 
        for c in range(0, len(jobs), per_call): 
            chunk = jobs[c:c + per_call] 
            items = []
            for p, k, spec in chunk:
                for s in (+1, -1):
                    items.append((ids[p], {"tag": f"{p}|{L}|{k}|{s}", "layer": L, "dir": spec,
                                           "sign": s, "eps": eps[(p, L)]}))
            got = _run(engine, items)
            for p, k, spec in chunk:
                plus, minus = got[f"{p}|{L}|{k}|1"], got[f"{p}|{L}|{k}|-1"]
                T = len(ids[p])
                if plus["rows"] != T or minus["rows"] != T:
                    raise RuntimeError(f"prompt {p}: worker saw {plus['rows']}/{minus['rows']} rows, "
                                       f"expected {T}; is prefix caching off?")
                acc.add(L, spec, jvp_from_sums(plus["sum"], minus["sum"], eps[(p, L)], T))
        log(f"[jlens] layer {L}: {len(jobs)} pairs done ({time.time() - t0:.0f}s)")

    J = acc.result()
    if out_path:
        save_jlens(out_path, J, {
            "model": engine.llm_engine.model_config.model, "layers": layers, "mode": mode,
            "n_dirs": n_dirs, "eps_rel": eps_rel, "n_prompts": len(ids), "seed": seed,
            "dtype": str(engine.llm_engine.model_config.dtype), "estimator": "central difference",
            "normalization": NORMALIZATION})
        log(f"[jlens] saved {out_path}")
    return J

