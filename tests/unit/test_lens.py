"""CPU-only checks of the logit lens / J-lens code (no vLLM engine)."""
import json

import pytest
import torch

from mia.analyzers.lens_analyzer import LensAnalyzer
from mia.utils.lens.directions import gauss_seed, unit_direction
from mia.utils.lens.jlens import (JLensAccumulator, jvp_from_sums, load_jlens, pair_count,
                                  save_jlens)
from mia.utils.lens.weights import Unembed, load_unembed

D, T = 6, 5


def _toy_model(seed=0):
    """A causal two-block residual model on (T, D) streams; position t' sees only t <= t'."""
    g = torch.Generator().manual_seed(seed)
    A1, B1, A2, B2 = (0.4 * torch.randn(D, D, generator=g, dtype=torch.float64) for _ in range(4))

    def block(H, A, B):
        csum = torch.cumsum(H, 0) / torch.arange(1, H.shape[0] + 1, dtype=H.dtype).unsqueeze(1)
        return H + torch.tanh(H @ A + csum @ B)

    return lambda H: block(block(H, A1, B1), A2, B2)


def _exact_pair_mean(F, H):
    """(1 / #pairs) sum_{t <= t'} dF^{t'} / dH^t, by autograd."""
    Jfull = torch.autograd.functional.jacobian(F, H)          # (T, D, T, D)
    Tn = H.shape[0]
    tot = sum(Jfull[tp, :, t, :] for tp in range(Tn) for t in range(tp + 1))
    return tot / pair_count(Tn)


def _fd(F, H, spec, eps):
    u_hat, _ = unit_direction(spec, D)
    s_plus = F(H + eps * u_hat).sum(0)
    s_minus = F(H - eps * u_hat).sum(0)
    return jvp_from_sums(s_plus, s_minus, eps, H.shape[0])


def test_identity_model_gives_diagonal_weight():
    """With F = identity only the T diagonal pairs contribute: J = T / #pairs * I = 2 / (T + 1) I."""
    acc = JLensAccumulator([1], D)
    H = torch.randn(T, D, dtype=torch.float64)
    for i in range(D):
        spec = {"kind": "basis", "i": i}
        acc.add(1, spec, _fd(lambda X: X, H, spec, 1e-3))
    torch.testing.assert_close(acc.result()[1], 2.0 / (T + 1) * torch.eye(D, dtype=torch.float64))


def test_basis_fd_matches_autograd():
    F = _toy_model()
    prompts = [torch.randn(T, D, dtype=torch.float64, generator=torch.Generator().manual_seed(s))
               for s in range(3)]
    exact = sum(_exact_pair_mean(F, H) for H in prompts) / len(prompts)

    acc = JLensAccumulator([1], D)
    for H in prompts:
        for i in range(D):
            spec = {"kind": "basis", "i": i}
            acc.add(1, spec, _fd(F, H, spec, 1e-4))
    rel = (acc.result()[1] - exact).norm() / exact.norm()
    assert rel < 1e-6, rel


def test_gauss_mode_is_unbiased():
    F = _toy_model(1)
    H = torch.randn(T, D, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    exact = _exact_pair_mean(F, H)
    acc = JLensAccumulator([1], D)
    for k in range(3000):
        spec = {"kind": "gauss", "seed": gauss_seed(0, 0, 1, k)}
        acc.add(1, spec, _fd(F, H, spec, 1e-4))
    rel = (acc.result()[1] - exact).norm() / exact.norm()
    assert rel < 0.15, rel


def test_directions_are_deterministic_unit_vectors():
    a, na = unit_direction({"kind": "gauss", "seed": 42}, D)
    b, nb = unit_direction({"kind": "gauss", "seed": 42}, D)
    assert torch.equal(a, b) and na == nb
    assert abs(float(a.norm()) - 1.0) < 1e-12
    e, n = unit_direction({"kind": "basis", "i": 2}, D)
    assert n == 1.0 and e[2] == 1.0 and e.sum() == 1.0


def _toy_unembed(V=11, offset=0.0):
    g = torch.Generator().manual_seed(3)
    return Unembed(W_U=torch.randn(V, D, generator=g), norm_w=torch.rand(D, generator=g) + 0.5,
                   eps=1e-6, offset=offset, num_layers=3, hidden_size=D)


def _manual(U, h):
    n = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + U.eps) * (U.norm_w + U.offset)
    return torch.log_softmax(n @ U.W_U.T, -1)


def test_lens_analyzer_readout(tmp_path):
    U = _toy_unembed()
    h1 = [torch.randn(4, D), torch.randn(2, D)]           
    h3 = [torch.randn(4, D), torch.randn(2, D)]
    probes = {"hs_cache": {
        "model.layers.0": {"hidden_states": h1, "layer_num": 1, "hs_mode": "all_tokens"},
        "model.layers.2": {"hidden_states": h3, "layer_num": 3, "hs_mode": "all_tokens"},
    }}
    J1 = torch.randn(D, D)
    path = str(tmp_path / "j.safetensors")
    save_jlens(path, {1: J1}, {"model": "toy"})
    J, meta = load_jlens(path)
    assert meta["model"] == "toy" and torch.allclose(J[1], J1)

    an = LensAnalyzer("", {})
    an._unembed, an._unembed_key = U, ("toy", None, "cpu")
    spec = {"model": "toy", "k": 3, "positions": "all"}

    logit = an.analyze(spec, probes=probes)["layers"]
    want1 = _manual(U, torch.cat(h1)).topk(3, -1)
    assert torch.equal(logit[1]["token_ids"], want1.indices)

    jac = an.analyze({**spec, "lens": "jacobian", "jlens_path": path}, probes=probes)["layers"]
    want1 = _manual(U, torch.cat(h1) @ J1.T).topk(3, -1)
    torch.testing.assert_close(jac[1]["logprobs"], want1.values)
    assert torch.equal(jac[3]["token_ids"], logit[3]["token_ids"])

    last = an.analyze({"model": "toy", "k": 1}, probes=probes)["layers"]
    assert last[1]["token_ids"].shape == (1, 1)


def test_load_unembed_tied_and_gemma(tmp_path):
    from safetensors.torch import save_file
    emb, nw = torch.randn(9, D), torch.randn(D)
    save_file({"model.embed_tokens.weight": emb, "model.norm.weight": nw},
              str(tmp_path / "model.safetensors"))
    cfg = {"model_type": "gemma2", "tie_word_embeddings": True, "rms_norm_eps": 1e-5,
           "num_hidden_layers": 4, "hidden_size": D}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    U = load_unembed(str(tmp_path))
    assert torch.equal(U.W_U, emb) and U.offset == 1.0 and U.eps == 1e-5 and U.num_layers == 4

    cfg.update(model_type="qwen2", tie_word_embeddings=False)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(Exception):
        load_unembed(str(tmp_path))                        