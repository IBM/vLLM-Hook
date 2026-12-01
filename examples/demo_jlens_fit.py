"""Fit Jacobian-lens matrices J_l with forward passes only (no backprop), on the jvp_probe worker.

For each prompt, layer l and direction u, two eager forward passes add +eps*u and -eps*u to the
residual stream after layer l at every position; the difference of the position-summed final
residuals, over 2*eps, is one pair-summed Jacobian-vector product. See mia/utils/lens/jlens.py.

Run from the repo root:
    python examples/demo_jlens_fit.py
Env: MIA_DEMO_MODEL, MIA_JLENS_LAYERS ("6,12,18"), MIA_JLENS_MODE ("gauss" | "basis"),
     MIA_JLENS_NDIRS (gauss only), MIA_JLENS_EPS (relative step), MIA_JLENS_DTYPE, MIA_JLENS_OUT.
"""
import multiprocessing as mp
import os
import time

from mia import MiaLLM
from mia.utils.lens import fit_jlens

MODEL = os.environ.get("MIA_DEMO_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
LAYERS = [int(x) for x in os.environ.get("MIA_JLENS_LAYERS", "6,12,18").split(",")]
MODE = os.environ.get("MIA_JLENS_MODE", "gauss")
N_DIRS = int(os.environ.get("MIA_JLENS_NDIRS", "256"))
EPS = float(os.environ.get("MIA_JLENS_EPS", "1e-3"))
DTYPE = os.environ.get("MIA_JLENS_DTYPE", "float32")
OUT = os.environ.get("MIA_JLENS_OUT", f"cache/jlens/{MODEL.split('/')[-1]}.safetensors")

PROMPTS = [
    "The capital of France is",
    "Water boils at a temperature of",
    "The opposite of hot is",
    "In 1969, the first person to walk on the moon was",
    "A triangle has three sides, and a square has",
    "The chemical symbol for gold is",
    "She opened the umbrella because it was",
    "The largest planet in our solar system is",
    "To make tea, first boil the",
    "The author of Romeo and Juliet is",
    "Monday comes before",
    "A doctor works in a",
    "The color of a clear daytime sky is",
    "Ice is the solid form of",
    "Two plus two equals",
    "The Eiffel Tower is located in",
]


def main():
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    llm = MiaLLM(model=MODEL, worker_name="jvp_probe", enforce_eager=True,
                 enable_prefix_caching=False, dtype=DTYPE,
                 gpu_memory_utilization=0.6, max_model_len=512)
    t0 = time.time()
    J = fit_jlens(llm, PROMPTS, LAYERS, mode=MODE, n_dirs=N_DIRS, eps_rel=EPS, out_path=OUT)
    print(f"[evidence] fitted layers {sorted(J)} in {time.time() - t0:.0f}s -> {OUT}")
    for L, M in sorted(J.items()):
        diag = float(M.diagonal().mean())
        off = float((M - M.diagonal().diag()).abs().mean())
        print(f"  J_{L}: {M.shape[0]}x{M.shape[1]}  mean diag {diag:+.4f}  mean |off-diag| {off:.4f}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    main()