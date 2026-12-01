
from __future__ import annotations 

import dataclasses
import json 
import os 
from typing import Dict, Optional 

import torch 

from mia.errors import MiaConfigurationError 

_OFFSET_NORM_TYPES = ("gemma", "gemma2", "gemma3", "gemma3_text")

_NORM_KEYS = ("model.norm.weight", "language_model.model.norm.weight", "model.language_model.norm.weight")
_HEAD_KEYS = ("lm_head.weight", "language_model.lm_head.weight")
_EMBED_KEYS = ("model.embed_tokens.weight", "language_model.model.embed_tokens.weight", "model.language_model.embed_tokens.weight")

@dataclasses.dataclass
class Unembed: 
    """The model's readout: logits = W_U @ rms_norm(z)."""
    W_U: torch.Tensor
    norm_w: torch.Tensor 
    eps: float 
    offset: float 
    num_layers: int 
    hidden_size: int 

    def rms_norm(self, z: torch.Tensor) -> torch.Tensor: 
        z = z.float()
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + self.eps) 
        return z * (self.norm_w.float() + self.offset) 

    def logits(self, z:torch.Tensor) -> torch.Tensor: 
        """(T, d) residual-stream rows -> (T, vocab) logits"""
        n = self.rms_norm(z.to(self.W_U.device))
        return n @ self.W_U.float().T 

def _checkpoint_dir(model: str, download_dir: Optional[str]) -> str: 
    if os.path.isdir(model): 
        return model 
    from huggingface_hub import snapshot_download 
    
    return snapshot_download(model, cache_dir=download_dir, allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"])

def _tensor_files(ckpt: str) -> Dict[str, str]:
    """Map every tensor name to the safetensors file holding it."""
    index = os.path.join(ckpt, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            wm = json.load(f)["weight_map"]
        return {k: os.path.join(ckpt, v) for k, v in wm.items()}
    single = os.path.join(ckpt, "model.safetensors")
    if not os.path.exists(single):
        raise MiaConfigurationError(f"no safetensors checkpoint under {ckpt}")
    from safetensors import safe_open
    with safe_open(single, "pt") as f:
        return {k: single for k in f.keys()}
    
def _read(files: Dict[str, str], keys) -> Optional[torch.Tensor]:
    from safetensors import safe_open 
    for k in keys: 
        if k in files:
            with safe_open(files[k], "pt") as f: 
                return f.get_tensor(k)
    return None 

def load_unembed(model: str, download_dir: Optional[str] = None, device: str = "cpu", dtype: torch.dtype = torch.float32) -> Unembed: 
    ckpt = _checkpoint_dir(model, download_dir)
    with open(os.path.join(ckpt, "config.json")) as f: 
        cfg = json.load(f)
    text = cfg.get("text_config", cfg)

    files = _tensor_files(ckpt) 
    norm_w = _read(files, _NORM_KEYS)
    if norm_w is None: 
        raise MiaConfigurationError(f"final norm weight not found; tried {_NORM_KEYS}")
   
    W_U = _read(files, _HEAD_KEYS)
    if W_U is None: 
        if not cfg.get("tie_word_embeddings", text.get("tie_word_embeddings", False)): 
            raise MiaConfigurationError("no lm_head.weight and the model does not tie embeddings")
        W_U = _read(files, _EMBED_KEYS)
        if W_U is None:
            raise MiaConfigurationError(f"tied embeddings not found; tried {_EMBED_KEYS}")

    model_type = str(text.get("model_type", cfg.get("model_type",""))).lower()
    eps = float(text.get("rms_norm_eps", text.get("layer_norm_epsilon", 1e-6)))
    return Unembed(
            W_U=W_U.to(device=device, dtype=dtype),
            norm_w=norm_w.to(device=device, dtype=dtype),
            eps=eps,
            offset=1.0 if model_type in _OFFSET_NORM_TYPES else 0.0,
            num_layers=int(text["num_hidden_layers"]),
            hidden_size=int(text["hidden_size"]),
            )
