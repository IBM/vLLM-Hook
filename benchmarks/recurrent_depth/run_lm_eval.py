#!/usr/bin/env python3
"""Run lm-eval on Adaptive Raven or Ouro (fixed depth, calibrated policy, or legacy ρ sweep).

Examples::

    # Fixed-depth Pareto arm
    python benchmarks/recurrent_depth/run_lm_eval.py --backend vllm \\
        --tasks gsm8k --num-fewshot 5 --sweep-fixed 4,8,16,32

    # Matched-prefill fixed arm: prefill=32, sweep only decode depth
    python benchmarks/recurrent_depth/run_lm_eval.py --backend vllm \\
        --tasks gsm8k --num-fewshot 5 --prefill-steps 32 \\
        --sweep-fixed-decode 2,4,8,16,32

    # Calibrated adaptive policy (margin AND top1_stability; not ρ)
    python benchmarks/recurrent_depth/run_lm_eval.py --backend vllm \\
        --tasks gsm8k --num-fewshot 5 --num-steps 32 \\
        --policy-manifest benchmarks/recurrent_depth/calibration/huginn_gsm8k_r32.json

    # HF stock adaptive (ρ) vs vLLM calibrated policy (12GB: few-shot 0, small limit)
    bash benchmarks/recurrent_depth/run_hf_vs_vllm_gsm8k.sh

    # Full-depth trajectory for offline calibration (use --limit 64–256)
    python benchmarks/recurrent_depth/run_lm_eval.py --backend vllm \\
        --tasks gsm8k --num-fewshot 5 --num-steps 32 --rho 0 --limit 64 \\
        --capture-trajectory --prediction-metrics

    # Documents 128..255 of the gsm8k test split
    python benchmarks/recurrent_depth/run_lm_eval.py --backend vllm \\
        --tasks gsm8k --num-fewshot 5 --samples 128:256

    # Ouro fixed depth, or native-gate Q-exit
    python benchmarks/recurrent_depth/run_lm_eval.py --backend vllm \\
        --model-family ouro --tasks gsm8k --num-fewshot 5 --num-steps 4
    python benchmarks/recurrent_depth/run_lm_eval.py --backend vllm \\
        --model-family ouro --tasks gsm8k --num-fewshot 5 --num-steps 4 \\
        --condition native_gate=0.5
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

import lm_eval
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "vllm_hook_plugins"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

# pyright: reportUnknownVariableType=false
# pyright: reportCallIssue=false
# pyright: reportAttributeAccessIssue=false
# pyright: reportArgumentType=false

_T = TypeVar("_T")


def _dist_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gpu_driver() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    return lines[0] if lines else None


def environment_metadata(args: argparse.Namespace) -> Dict[str, Any]:
    """Versions and serving knobs recorded with every run JSON."""
    batch: Any = args.batch_size
    try:
        batch = int(batch)
    except (TypeError, ValueError):
        pass
    vllm_backend = args.backend == "vllm"
    return {
        "recorded_at_run": True,
        "python": sys.version.split()[0],
        "vllm": _dist_version("vllm") if vllm_backend else None,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "driver": _gpu_driver(),
        "lm_eval": _dist_version("lm_eval") or getattr(lm_eval, "__version__", None),
        "batch_size": batch,
        "max_model_len": args.max_model_len if vllm_backend else None,
        "gpu_memory_utilization": args.gpu_memory_utilization if vllm_backend else None,
        "num_gpu_blocks_override": (
            getattr(args, "num_gpu_blocks_override", None) if vllm_backend else None
        ),
        "dtype": args.dtype,
    }


def warn_if_unlocked() -> None:
    """Warn when the live stack differs from the frozen paper lock."""
    lock = _ROOT / "requirements.lock"
    if not lock.is_file():
        return
    pinned = {}
    for line in lock.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "==" not in line:
            continue
        name, version = line.split("==", 1)
        pinned[name.lower()] = version
    live = {
        "vllm": _dist_version("vllm"),
        "torch": _dist_version("torch"),
        "lm_eval": _dist_version("lm_eval"),
    }
    drift = [
        f"{name} live={live[name]} lock={pinned[name]}"
        for name in live
        if name in pinned and live[name] != pinned[name]
    ]
    if drift:
        print("environment differs from requirements.lock: " + "; ".join(drift), flush=True)


def _parse_csv(s: Optional[str], cast: Callable[[str], _T]) -> List[_T]:
    if not s:
        return []
    return [cast(part.strip()) for part in s.split(",") if part.strip()]


def _parse_condition(spec: str) -> Dict[str, Any]:
    try:
        readout, threshold = spec.rsplit("=", 1)
        return {"readout": readout.strip(), "threshold": float(threshold)}
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("condition must be READOUT=THRESHOLD") from exc


def _task_list(s: str) -> List[str]:
    return _parse_csv(s, str)


def _sample_indices(text: str) -> List[int]:
    """``128:256`` (end exclusive) or ``10,250,400``."""
    if ":" in text:
        start_s, end_s = text.split(":", 1)
        start = int(start_s) if start_s.strip() else 0
        end = int(end_s)
        if start < 0 or end <= start:
            raise SystemExit(f"--samples range must satisfy 0 <= start < end, got {text!r}")
        return list(range(start, end))
    idxs = sorted({int(part) for part in text.split(",") if part.strip()})
    if not idxs or idxs[0] < 0:
        raise SystemExit("--samples indices must be integers >= 0")
    return idxs


def _samples_for_tasks(spec: str, tasks: List[str]) -> Dict[str, List[int]]:
    """Map each ``--tasks`` name to document indices in that task's eval split."""
    spec = spec.strip()
    if spec.startswith("{"):
        raw = json.loads(spec)
        return {str(name): sorted(set(idxs)) for name, idxs in raw.items()}
    idxs = _sample_indices(spec)
    return {task: list(idxs) for task in tasks}


def _resolve_policy(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    if args.policy_manifest is not None:
        if args.condition:
            raise SystemExit("--policy-manifest cannot be combined with --condition")
        manifest = json.loads(args.policy_manifest.read_text())
        policy = manifest.get("policy")
        if not isinstance(policy, dict):
            raise SystemExit(f"{args.policy_manifest} has no 'policy' block")
        return policy
    if not args.condition:
        return None
    return {
        "enabled": True,
        "conditions": args.condition,
        "combine": args.condition_combine,
        "confirmation_conditions": args.confirmation_condition,
        "confirmation_combine": args.confirmation_combine,
        "min_steps": args.min_steps,
        "patience": args.patience,
    }


def _run_cfg(
    args: argparse.Namespace,
    *,
    arm: str,
    rho: float = 0.0,
    num_steps: Optional[int] = None,
    fixed_decode_steps: Optional[int] = None,
    policy: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "arm": arm,
        "rho": rho,
        "num_steps": num_steps,
        "fixed_decode_steps": fixed_decode_steps,
        "min_steps": args.min_steps,
        "baseline": args.baseline,
        "policy": policy,
    }


def _configs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    policy = _resolve_policy(args)
    fixed = _parse_csv(args.sweep_fixed, int)
    fixed_decode = _parse_csv(args.sweep_fixed_decode, int)
    rhos = _parse_csv(args.sweep_rho, float)
    if policy and rhos:
        raise SystemExit("an explicit exit policy cannot be combined with --sweep-rho")

    cfgs = [_run_cfg(args, arm="fixed", num_steps=r) for r in fixed]
    if fixed_decode:
        if args.prefill_steps is None:
            raise SystemExit("--sweep-fixed-decode requires --prefill-steps")
        invalid = [r for r in fixed_decode if r < 1 or r > args.prefill_steps]
        if invalid:
            raise SystemExit(
                "fixed decode depths must be between 1 and --prefill-steps "
                f"({args.prefill_steps}); got {invalid}"
            )
        cfgs.extend(
            _run_cfg(
                args,
                arm="fixed_matched_prefill",
                num_steps=args.prefill_steps,
                fixed_decode_steps=r,
            )
            for r in fixed_decode
        )
    if rhos:
        if args.num_steps is None:
            raise SystemExit("--sweep-rho requires --num-steps (r_max cap)")
        cfgs.extend(
            _run_cfg(args, arm="adaptive", rho=rho, num_steps=args.num_steps)
            for rho in rhos
        )
    if policy:
        if args.num_steps is None:
            raise SystemExit("an explicit exit policy requires --num-steps (r_max cap)")
        cfgs.append(_run_cfg(args, arm="adaptive", num_steps=args.num_steps, policy=policy))

    if cfgs:
        return cfgs
    return [
        _run_cfg(
            args,
            arm="adaptive" if policy or args.rho or args.baseline else "fixed",
            rho=args.rho,
            num_steps=args.num_steps,
            policy=policy,
        )
    ]


def _slug(cfg: Dict[str, Any], backend: str) -> str:
    parts = [backend, cfg["arm"], f"rho{cfg['rho']}"]
    if cfg.get("fixed_decode_steps") is not None:
        parts.extend(
            [
                f"prefill{cfg['num_steps']}",
                f"decode{cfg['fixed_decode_steps']}",
            ]
        )
    elif cfg.get("num_steps") is not None:
        parts.append(f"r{cfg['num_steps']}")
    if cfg.get("baseline"):
        parts.append(f"base-{cfg['baseline']}")
    if policy := cfg.get("policy"):
        parts.append(
            "policy-"
            + "-".join(f"{c['readout']}{c['threshold']}" for c in policy["conditions"])
        )
    return "_".join(parts)


def _build_lm(args: argparse.Namespace, cfg: Dict[str, Any]):
    family = getattr(args, "model_family", "raven")
    if args.backend == "hf":
        if family != "raven":
            raise SystemExit("HF eval currently supports --model-family raven only")
        if cfg.get("fixed_decode_steps") is not None:
            raise SystemExit("matched-prefill fixed decode requires --backend vllm")
        if cfg.get("policy") is not None:
            raise SystemExit(
                "calibrated composite policies are vLLM-only; "
                "HF adaptive uses --rho or --baseline"
            )
        from raven_lm_eval import AdaptiveRavenLM

        return AdaptiveRavenLM(
            pretrained=args.model,
            rho=cfg["rho"],
            min_steps=cfg["min_steps"],
            num_steps=cfg["num_steps"],
            baseline=cfg["baseline"],
            dtype=args.dtype,
            device=args.device,
            batch_size=args.batch_size,
            max_gen_toks=args.max_gen_toks,
            trust_remote_code=True,
        )

    if family == "ouro":
        from ouro_lm_eval_vllm import AdaptiveOuroVLLMLM

        lm_cls = AdaptiveOuroVLLMLM
    else:
        from raven_lm_eval_vllm import AdaptiveRavenVLLMLM

        lm_cls = AdaptiveRavenVLLMLM

    return lm_cls(
        pretrained=args.model,
        rho=cfg["rho"],
        min_steps=cfg["min_steps"],
        num_steps=cfg["num_steps"],
        fixed_decode_steps=cfg["fixed_decode_steps"],
        capture_trajectory=args.capture_trajectory,
        compute_prediction_metrics=args.prediction_metrics,
        policy=cfg["policy"],
        dtype=args.dtype,
        batch_size=args.batch_size,
        max_gen_toks=args.max_gen_toks,
        trust_remote_code=True,
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        **(
            {"num_gpu_blocks_override": args.num_gpu_blocks_override}
            if getattr(args, "num_gpu_blocks_override", None) is not None
            else {}
        ),
    )


def _shutdown_vllm(lm) -> None:
    model = getattr(lm, "model", None)
    engine = getattr(model, "llm_engine", None)
    if engine is None:
        return
    if hasattr(engine, "reset_prefix_cache"):
        try:
            engine.reset_prefix_cache()
        except Exception:
            pass
    core = getattr(engine, "engine_core", None)
    if core is not None and hasattr(core, "shutdown"):
        try:
            core.shutdown()
        except Exception:
            pass


def run_one(
    args: argparse.Namespace,
    cfg: Dict[str, Any],
    *,
    trajectory_path: Optional[Path] = None,
    tasks: Optional[List[Any]] = None,
    samples: Optional[Dict[str, List[int]]] = None,
) -> Dict[str, Any]:
    lm = _build_lm(args, cfg)
    try:
        lm.reset_exit_stats()
        if samples is None and args.samples:
            samples = _samples_for_tasks(args.samples, _task_list(args.tasks))
        results = lm_eval.simple_evaluate(
            model=lm,
            tasks=tasks if tasks is not None else _task_list(args.tasks),
            num_fewshot=args.num_fewshot,
            batch_size=args.batch_size,
            limit=args.limit,
            samples=samples,
            random_seed=args.seed,
            numpy_random_seed=args.seed,
            torch_random_seed=args.seed,
            log_samples=args.log_samples,
        )

        exit_stats = lm.exit_stats()
        trajectory_summary = None
        if args.capture_trajectory and trajectory_path is not None:
            from trajectory_io import write_trajectory_parquet

            trajectory_summary = write_trajectory_parquet(
                lm.take_trajectory_samples() or [],
                trajectory_path,
            )
            exit_stats["trajectory"] = {
                k: trajectory_summary[k]
                for k in ("path", "n_rows", "n_forwards", "n_decode_rows", "n_prediction_rows")
            }

        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": args.backend,
            "model_family": getattr(args, "model_family", "raven"),
            "model": args.model,
            "tasks": _task_list(args.tasks),
            "num_fewshot": args.num_fewshot,
            "limit": args.limit,
            "samples": samples,
            "seed": args.seed,
            "config": cfg,
            "environment": environment_metadata(args),
            "exit_stats": exit_stats,
            "results": results.get("results") if isinstance(results, dict) else results,
            "n-shot": results.get("n-shot") if isinstance(results, dict) else None,
        }
        if trajectory_summary is not None:
            payload["trajectory"] = trajectory_summary
        if args.log_samples and isinstance(results, dict) and "samples" in results:
            payload["samples"] = results["samples"]
        return payload
    finally:
        _shutdown_vllm(lm)
        del lm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=("hf", "vllm"), default="vllm")
    p.add_argument("--model-family", choices=("raven", "ouro"), default="raven")
    p.add_argument("--model", default=None)
    p.add_argument("--tasks", default="gsm8k")
    p.add_argument("--num-fewshot", type=int, default=5)
    p.add_argument("--batch-size", default="1")
    p.add_argument("--limit", type=float, default=None)
    p.add_argument(
        "--samples",
        default=None,
        help="Document indices in the eval split of each --tasks name. "
        "A half-open range 128:256, a list 10,250,400, or JSON "
        '\'{"gsm8k": [128, 129]}\'. Use the task name lm-eval evaluates '
        "(gsm8k, minerva_math500, hendrycks_math500, minerva_math_algebra). "
        "Incompatible with --limit.",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device", default="cuda", help="HF only")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="vLLM only")
    p.add_argument("--max-model-len", type=int, default=4096, help="vLLM only")
    p.add_argument(
        "--num-gpu-blocks-override",
        type=int,
        default=None,
        help="vLLM only. Pin the KV cache to this many GPU blocks.",
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--log-samples", action="store_true")

    p.add_argument("--rho", type=float, default=0.0, help="legacy contraction threshold (single run)")
    p.add_argument("--min-steps", type=int, default=1)
    p.add_argument("--num-steps", type=int, default=None, help="Recurrence cap / fixed depth")
    p.add_argument(
        "--baseline",
        default=None,
        help="HF only. Huginn generate_with_adaptive_compute criterion: "
        "latent-diff|kl|entropy-diff|argmax-stability|minp-kl|none",
    )
    p.add_argument("--capture-trajectory", action="store_true")
    p.add_argument("--prediction-metrics", action="store_true")
    p.add_argument("--condition", action="append", type=_parse_condition, default=[])
    p.add_argument("--confirmation-condition", action="append", type=_parse_condition, default=[])
    p.add_argument("--condition-combine", choices=("all", "any"), default="all")
    p.add_argument("--confirmation-combine", choices=("all", "any"), default="all")
    p.add_argument("--patience", type=int, default=1)
    p.add_argument(
        "--max-gen-toks",
        type=int,
        default=256,
        help="lm-eval max_gen_toks (keep small on 12GB HF GSM8K)",
    )
    p.add_argument(
        "--policy-manifest",
        type=Path,
        default=None,
        help="Frozen CalibrationManifest JSON from analyze_signals.py",
    )

    p.add_argument("--sweep-fixed", default=None, help="e.g. 4,8,16,32")
    p.add_argument(
        "--sweep-fixed-decode",
        default=None,
        help="fixed decode-depth grid with a shared --prefill-steps cap, e.g. 2,4,8,16,32",
    )
    p.add_argument(
        "--prefill-steps",
        type=int,
        default=None,
        help="prefill recurrence for --sweep-fixed-decode (use 32 to match adaptive)",
    )
    p.add_argument(
        "--sweep-rho",
        default=None,
        help="legacy contraction ρ grid; prefer --policy-manifest after calibration",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.model is None:
        args.model = (
            "ByteDance/Ouro-1.4B"
            if args.model_family == "ouro"
            else "tomg-group-umd/huginn-0125"
        )
    if args.samples and args.limit is not None:
        raise SystemExit("--samples and --limit cannot be used together")
    warn_if_unlocked()
    try:
        import lm_eval  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            'lm_eval is not installed. Run: pip install "lm_eval[hf]" datasets\n'
            f"Original error: {e}"
        ) from e

    if args.output_dir is None:
        args.output_dir = _ROOT / "benchmarks" / "recurrent_depth" / "results" / args.backend
    args.output_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = args.output_dir / "trajectories"
    if args.capture_trajectory:
        traj_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for cfg in _configs(args):
        slug = _slug(cfg, args.backend)
        print(f"=== run {slug} ===", flush=True)
        traj_path = (traj_dir / f"{slug}.parquet") if args.capture_trajectory else None
        payload = run_one(args, cfg, trajectory_path=traj_path)
        out = args.output_dir / f"{slug}.json"
        out.write_text(json.dumps(payload, indent=2, default=str))
        print(f"wrote {out}", flush=True)
        if traj_path and payload.get("trajectory"):
            print(f"wrote {traj_path} ({payload['trajectory']['n_rows']} rows)", flush=True)
        summary.append(
            {
                "file": str(out),
                "backend": args.backend,
                "config": cfg,
                "exit_stats": payload["exit_stats"],
                "trajectory": payload.get("trajectory"),
                "results": payload["results"],
            }
        )

    index = args.output_dir / "sweep_summary.json"
    index.write_text(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "backend": args.backend,
                "model_family": args.model_family,
                "model": args.model,
                "tasks": _task_list(args.tasks),
                "environment": environment_metadata(args),
                "runs": summary,
            },
            indent=2,
            default=str,
        )
    )
    print(f"wrote {index}", flush=True)


if __name__ == "__main__":
    main()
