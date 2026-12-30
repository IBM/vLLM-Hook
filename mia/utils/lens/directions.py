from __future__ import annotations 

import hashlib 
from typing import Dict, Tuple 

import torch 

def gauss_seed(seed: int, prompt: int, layer: int, k:int) -> int:
    """A stable 60bit seed for direction ``k`` of ``(prompt, layer)``."""

    h = hashlib.sha256(f"{seed}:{prompt}:{layer}:{k}".encode()).hexdigest()
    return int(h[:15], 16)

def unit_direction(spec: Dict, d: int) -> Tuple[torch.Tensor, float]:
    """(u_hat, ||u||): basis -> e_i, norm 1; gauss -> u ~ N(0, I) from the seed, perturb along u/||u||"""
    kind = spec.get("kind")
    if kind == "basis": 
        i = int(spec["i"])
        if not 0 <= i < d:
            raise ValueError(f"basis index {i} outside [0, {d})")
        u = torch.zeros(d, dtype=torch.float64)
        u[i] = 1.0 
        return u, 1.0

    if kind == "gauss":
        g = torch.Generator().manual_seed(int(spec["seed"]))
        u = torch.randn(d, generator=g, dtype=torch.float64)
        n = float(u.norm())
        return u / n, n 

    raise ValueError(f"Unknown direction kind {kind!r}; use 'basis' or 'gauss'")

