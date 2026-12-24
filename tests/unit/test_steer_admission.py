"""CPU-only: an invalid steering request is refused at admission, in graph and eager mode."""
import asyncio
from types import SimpleNamespace

import pytest
import torch

import mia.core._plugin as plugin
from mia.errors import MiaConfigurationError
from mia.workers.steer_worker import SteerWorker, _steer_rows

HIDDEN, LAYERS = 8, 4


@pytest.fixture(params=[True, False], ids=["graph", "eager"])
def engine(request, monkeypatch):
    monkeypatch.delenv("MIA_STEER_CONFIG", raising=False)
    monkeypatch.delenv("MIA_STEER_VECTOR_DIR", raising=False)
    monkeypatch.setattr(plugin, "_engine_graph", lambda _: request.param)
    text = SimpleNamespace(hidden_size=HIDDEN, num_hidden_layers=LAYERS)
    return SimpleNamespace(model_config=SimpleNamespace(hf_text_config=text), graph=request.param)


def _cfg(tmp_path, vector=None, **kw):
    path = tmp_path / "v.pt"
    torch.save({"dir": torch.ones(HIDDEN), "avg_proj": 1.0} if vector is None else vector, path)
    return {"vector_path": str(path), "method": "add_vector", "coefficient": 1.0,
            "optimal_layer": 1, **kw}


def _admit(engine, cfg):
    offline = plugin._refuse_bad_request(engine, {"steer": cfg})
    asyncio.run(plugin._refuse_bad_request_serve(engine, {"steer": cfg}))
    return offline


def _refused(engine, cfg):
    with pytest.raises(MiaConfigurationError):
        plugin._refuse_bad_request(engine, {"steer": cfg})
    with pytest.raises(MiaConfigurationError):
        asyncio.run(plugin._refuse_bad_request_serve(engine, {"steer": cfg}))


@pytest.mark.parametrize("kw", [
    {"coefficient": None}, {"coefficient": "high"}, {"coefficient": float("nan")},
    {"coefficient": float("inf")}, {"coefficient": 10 ** 400}, {"coefficient": [1]},
    {"method": "foo"}, {"method": None}, {"vector_path": None}, {"vector_path": ["v.pt"]},
    {"vector_path": "missing.pt"}, {"optimal_layer": float("inf")},
], ids=str)
def test_bad_config_is_refused(engine, tmp_path, kw):
    _refused(engine, _cfg(tmp_path, **kw))


@pytest.mark.parametrize("vector,method", [
    ({"dir": torch.ones(HIDDEN * 2), "avg_proj": 1.0}, "add_vector"),
    ({"dir": torch.ones(HIDDEN * 2), "avg_proj": 1.0}, "adjust_rs"),
    ({"dir": torch.ones(1)}, "add_vector"),
    ({"dir": torch.ones(LAYERS, HIDDEN)}, "add_vector"),
    ({"dir": "abc"}, "add_vector"),
    ({"vec": torch.ones(HIDDEN)}, "add_vector"),
    ({"dir": torch.ones(HIDDEN)}, "adjust_rs"),
    ({"dir": torch.ones(HIDDEN), "avg_proj": torch.ones(2)}, "adjust_rs"),
])
def test_bad_vector_is_refused(engine, tmp_path, vector, method):
    _refused(engine, _cfg(tmp_path, vector, method=method))


@pytest.mark.parametrize("kw", [
    {}, {"coefficient": "2.5"}, {"coefficient": -3}, {"optimal_layer": "all"},
    {"method": "adjust_rs", "coefficient": None},
], ids=str)
def test_valid_request_is_admitted(engine, tmp_path, kw):
    cfg = _cfg(tmp_path, **kw)
    assert _admit(engine, cfg) == (cfg["vector_path"] if engine.graph else None)


def test_request_that_steers_no_layer_is_still_admitted(engine, tmp_path):
    assert _admit(engine, _cfg(tmp_path, optimal_layer=LAYERS)) is None


@pytest.mark.parametrize("method", ["add_vector", "adjust_rs"])
def test_row_vector_steers_like_a_flat_one_in_eager(tmp_path, method):
    worker, rows, out = SteerWorker(), torch.randn(3, HIDDEN), []
    d = torch.randn(HIDDEN)
    for i, v in enumerate(({"dir": d, "avg_proj": 1.0},
                           {"dir": d.view(1, -1), "avg_proj": torch.ones(1, 1)})):
        path = tmp_path / f"{i}.pt"
        torch.save(v, path)
        worker._vector_cache = {}
        cfg = {"vector_path": str(path), "method": method, "coefficient": 1.0}
        out.append(_steer_rows(rows, cfg, worker._vector_cache_for(cfg)))
    assert torch.equal(*out)
