"""Logit lens and J-lens readouts on capture_hs: which token each layer is heading toward.

Wiring check: at the last layer the lens is the model's own head, so its top-1 must equal the
token vLLM generates (greedy). The J-lens part runs only if a fitted file exists
(examples/demo_jlens_fit.py)."""

import json
import multiprocessing as mp
import os
import tempfile

from vllm import SamplingParams

from mia import MiaLLM

MODEL = os.environ.get("MIA_DEMO_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
JLENS = os.environ.get("MIA_JLENS_OUT", f"cache/jlens/{MODEL.split('/')[-1]}.safetensors")
PROMPTS = ["The capital of France is", "The opposite of hot is", "Two plus two equals"]


def main():
    from transformers import AutoConfig
    N = AutoConfig.from_pretrained(MODEL).num_hidden_layers
    cfg = {"hidden_states": {"layers": list(range(1, N + 1)), "mode": "last_token"}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(cfg, f)

    llm = MiaLLM(model=MODEL, worker_name="capture_hs", analyzer_name="lens",
                 config_file=f.name, hook_dir="/dev/shm/mia",
                 gpu_memory_utilization=0.6, max_model_len=2048)
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    spec = {"model": MODEL, "k": 3, "tokenizer": llm.tokenizer}

    for prompt in PROMPTS:
        out = llm.generate(prompt, sp)
        gen_id = out[0].outputs[0].token_ids[0]
        probes = getattr(out[0], "probes", None)
        if probes is None:
            print(f"[evidence] no probes delivered for {prompt!r} (capture_hs returned nothing); skipping")
            continue
        logit = llm.analyze({**spec, "lens": "logit"}, probes=out[0].probes)["layers"]
        print(f"\nPrompt: {prompt!r} -> generated {llm.tokenizer.decode([gen_id])!r}")
        for L, r in logit.items():
            print(f"  logit  L{L:>2}: {r['tokens'][0]}")
        top1 = int(logit[N]["token_ids"][0, 0])
        print(f"[evidence] last-layer top-1 == generated token: {top1 == gen_id}")

        if os.path.exists(JLENS):
            from mia.utils.lens import load_jlens
            fitted = sorted(load_jlens(JLENS)[0])
            jl = llm.analyze({**spec, "lens": "jacobian", "jlens_path": JLENS,
                              "layers": fitted}, probes=out[0].probes)["layers"]
            for L, r in jl.items():
                print(f"  J-lens L{L:>2}: {r['tokens'][0]}   (logit lens: {logit[L]['tokens'][0]})")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    main()