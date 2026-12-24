#!/usr/bin/env python3
"""Plot quality vs decode recurrence or total token-steps from run_lm_eval JSON.

Example::

    python benchmarks/recurrent_depth/plot_pareto.py \\
        --results-dir benchmarks/recurrent_depth/results/vllm \\
        --task gsm8k --metric exact_match \\
        --x-axis all \\
        --out benchmarks/recurrent_depth/results/vllm/pareto_gsm8k.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

TASK_DEFAULT_METRICS = {
    "gsm8k": "exact_match",
    "math": "math_verify",
}


def default_metric(task: str, override: Optional[str] = None) -> str:
    if override:
        return override
    return TASK_DEFAULT_METRICS.get(task, "exact_match")


def _task_block(results: dict, task: str) -> Optional[dict]:
    if not results:
        return None
    block = results.get(task) or results.get(f"{task}")
    if block is None:
        for k, v in results.items():
            if task in k and isinstance(v, dict):
                return v
    return block if isinstance(block, dict) else None


def _metric_key(block: dict, metric: str) -> Optional[str]:
    if metric in block and isinstance(block[metric], (int, float)):
        return metric
    for k, v in block.items():
        if k.startswith(metric) and "_stderr" not in k and isinstance(v, (int, float)):
            return k
    return None


def _stderr_key(quality_key: str) -> str:
    if "," in quality_key:
        prefix, suffix = quality_key.split(",", 1)
        return f"{prefix}_stderr,{suffix}"
    return f"{quality_key}_stderr"


def _pooled_blocks(results: dict, prefix: str, metric: str) -> Tuple[Optional[float], Optional[float]]:
    """Sample-weighted mean across task blocks whose names start with ``prefix``."""
    weighted = 0.0
    total = 0
    variance = 0.0
    saw_stderr = True
    for name, block in results.items():
        if not str(name).startswith(prefix) or not isinstance(block, dict):
            continue
        key = _metric_key(block, metric)
        n = block.get("sample_len")
        if key is None or not isinstance(n, int) or n <= 0:
            continue
        quality = float(block[key])
        weighted += quality * n
        total += n
        raw = block.get(_stderr_key(key))
        if isinstance(raw, (int, float)):
            variance += (n * float(raw)) ** 2
        else:
            saw_stderr = False
    if total == 0:
        return None, None
    stderr = (variance ** 0.5) / total if saw_stderr else None
    return weighted / total, stderr


def _metric_from_results(
    results: dict, task: str, metric: str
) -> Tuple[Optional[float], Optional[float]]:
    """Return (quality, stderr) from an lm-eval results block."""
    if task == "math":
        return _pooled_blocks(results, "minerva_math_", metric)
    block = _task_block(results, task)
    if block is None:
        return None, None
    key = _metric_key(block, metric)
    if key is None:
        return None, None
    quality = float(block[key])
    stderr_key = _stderr_key(key)
    raw = block.get(stderr_key)
    stderr = float(raw) if isinstance(raw, (int, float)) else None
    return quality, stderr


def _sample_scores(path: Path, task: str, metric: str) -> Optional[Dict[Tuple[str, int], float]]:
    """Per-problem scores keyed by (task, doc_id). None if samples were not logged."""
    data = json.loads(path.read_text())
    samples = data.get("samples") or {}
    if task == "math":
        blocks = [
            (name, rows)
            for name, rows in samples.items()
            if str(name).startswith("minerva_math_")
        ]
    else:
        blocks = [(task, samples.get(task) or [])]
    if not blocks:
        return None
    # GSM8K logs both filters. The plotted metric is strict-match.
    want_filter = "strict-match" if task == "gsm8k" else "none"
    scores: Dict[Tuple[str, int], float] = {}
    for name, rows in blocks:
        if not rows or not isinstance(rows[0], dict) or metric not in rows[0]:
            return None
        for row in rows:
            if row.get("filter") != want_filter:
                continue
            scores[(name, int(row["doc_id"]))] = float(row[metric])
    return scores or None


def _paired_stderr(
    scores: Dict[Tuple[str, int], float],
    reference: Dict[Tuple[str, int], float],
) -> float:
    if set(scores) != set(reference):
        raise SystemExit("paired CI requires the same problems at both depths")
    diffs = [scores[key] - reference[key] for key in scores]
    n = len(diffs)
    var = np.var(diffs, ddof=1)
    return (var / n) ** 0.5


def _best_logged_depth(group: List[Dict[str, Any]], results_dir: Path, task: str, metric: str) -> int:
    logged = []
    for point in group:
        depth = point.get("fixed_decode_steps")
        if depth is None:
            continue
        if _sample_scores(results_dir / point["file"], task, metric) is None:
            continue
        logged.append(point)
    if not logged:
        raise SystemExit(f"no logged samples for {task}")
    best = max(logged, key=lambda p: (float(p["quality"]), -int(p["fixed_decode_steps"])))
    return int(best["fixed_decode_steps"])


def attach_paired_stderr(
    points: List[Dict[str, Any]],
    results_dir: Path,
    metric: Optional[str],
    reference_depth: Optional[int],
) -> List[Dict[str, Any]]:
    """Replace each stderr with the paired SE of accuracy minus the reference depth.

    ``reference_depth`` None means each task uses its highest-accuracy logged depth.
    ``metric`` None uses each point's own metric, so MATH can stay on math_verify
    while GSM8K stays on exact_match.
    """
    by_task: Dict[str, List[Dict[str, Any]]] = {}
    for point in points:
        by_task.setdefault(point["task"], []).append(point)
    kept: List[Dict[str, Any]] = []
    for task, group in by_task.items():
        task_metric = metric or str(group[0]["metric"])
        depth = (
            reference_depth
            if reference_depth is not None
            else _best_logged_depth(group, results_dir, task, task_metric)
        )
        ref_point = next(
            (p for p in group if p.get("fixed_decode_steps") == depth),
            None,
        )
        if ref_point is None:
            raise SystemExit(f"no depth {depth} result for {task}")
        ref_scores = _sample_scores(results_dir / ref_point["file"], task, task_metric)
        if ref_scores is None:
            raise SystemExit(f"{ref_point['file']} has no logged samples")
        for point in group:
            scores = _sample_scores(results_dir / point["file"], task, task_metric)
            if scores is None:
                continue
            point = dict(point)
            point["quality_stderr"] = _paired_stderr(scores, ref_scores)
            point["paired_reference_depth"] = depth
            kept.append(point)
    return kept


def load_points(results_dir: Path, task: str, metric: str) -> List[Dict[str, Any]]:
    points = []
    files = sorted(results_dir.glob("*.json"))
    for path in files:
        if path.name.startswith("sweep_summary") or path.name.startswith("pareto_"):
            continue
        data = json.loads(path.read_text())
        cfg = data.get("config") or {}
        stats = data.get("exit_stats") or {}
        # Adaptive exit is decode-only, so decode recurrence is the honest axis;
        # older result files only carry the all-token mean.
        r_bar = stats.get("mean_effective_r_decode")
        cost_basis = "decode"
        if r_bar is None:
            r_bar = stats.get("mean_effective_r")
            cost_basis = "all_tokens"
        if r_bar is None and cfg.get("rho", 0) == 0 and cfg.get("num_steps") is not None:
            r_bar = float(cfg["num_steps"])
            cost_basis = "configured"
        quality, stderr = _metric_from_results(data.get("results") or {}, task, metric)
        if r_bar is None or quality is None:
            continue
        points.append(
            {
                "file": path.name,
                "backend": data.get("backend"),
                "arm": cfg.get("arm")
                or ("fixed" if float(cfg.get("rho", 0)) == 0.0 else "adaptive"),
                "rho": cfg.get("rho"),
                "num_steps": cfg.get("num_steps"),
                "fixed_decode_steps": cfg.get("fixed_decode_steps"),
                "mean_effective_r": float(r_bar),
                "cost_basis": cost_basis,
                "mlp_token_steps": stats.get("mlp_token_steps"),
                "attn_token_steps": stats.get("attn_token_steps"),
                "quality": float(quality),
                "quality_stderr": stderr,
                "metric": metric,
                "task": task,
            }
        )
    return points


X_AXES = {
    "decode": {
        "key": "mean_effective_r",
        "scale": 1.0,
        "xlabel": r"Mean decode recurrence $\bar{r}_{\mathrm{decode}}$",
        "title": "quality vs mean decode recurrence",
        "suffix": "",
    },
    "mlp": {
        "key": "mlp_token_steps",
        "scale": 1e-6,
        "xlabel": r"MLP token-steps ($\times 10^{6}$, all tokens incl. prefill)",
        "title": "quality vs total MLP token-steps",
        "suffix": "_mlp",
    },
    "attn": {
        "key": "attn_token_steps",
        "scale": 1e-6,
        "xlabel": r"Attention token-steps ($\times 10^{6}$, all tokens incl. prefill)",
        "title": "quality vs total attention token-steps",
        "suffix": "_attn",
    },
}


def _yerr(points: List[Dict[str, Any]], ci_scale: float) -> Optional[List[float]]:
    if any(p.get("quality_stderr") is None for p in points):
        return None
    return [ci_scale * float(p["quality_stderr"]) for p in points]


def _x_values(points: List[Dict[str, Any]], spec: Dict[str, Any]) -> Optional[List[float]]:
    key = spec["key"]
    scale = float(spec["scale"])
    if any(p.get(key) is None for p in points):
        return None
    return [scale * float(p[key]) for p in points]


def _xlabel(points: List[Dict[str, Any]], x_axis: str) -> str:
    spec = X_AXES[x_axis]
    if x_axis != "decode":
        return spec["xlabel"]
    basis = {p.get("cost_basis") for p in points}
    if basis == {"decode"}:
        return spec["xlabel"]
    return r"Mean effective recurrence $\bar{r}$"


_TASK_STYLE = {
    "gsm8k": ("o", "-", "GSM8K", "#1f4e79"),
    "math": ("^", "-", "MATH", "#2e7d32"),
}


def plot(
    points: List[Dict[str, Any]],
    out: Path,
    title: str,
    *,
    ci_scale: float,
    x_axis: str,
    by_task: bool = False,
    paired_reference: Optional[str] = None,
) -> None:
    import matplotlib.pyplot as plt

    spec = X_AXES[x_axis]
    key = spec["key"]
    usable = [p for p in points if p.get(key) is not None]
    if not usable:
        raise SystemExit(f"no points have {key} for --x-axis {x_axis}")

    if by_task:
        order = []
        for point in usable:
            if point["task"] not in order:
                order.append(point["task"])
        order = [name for name in ("gsm8k", "math") if name in order] + [
            name for name in order if name not in ("gsm8k", "math")
        ]
        series = []
        for name in order:
            group = [p for p in usable if p["task"] == name]
            group.sort(key=lambda p: float(p[key]))
            marker, linestyle, label, color = _TASK_STYLE.get(
                name, ("o", "-", name, "#1f4e79")
            )
            metric_name = group[0].get("metric")
            if name == "math" and metric_name == "math_verify":
                label = "MATH math_verify"
            series.append((group, marker, linestyle, label, color))
        fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
    else:
        fixed = [p for p in usable if p["arm"] == "fixed"]
        fixed_matched = [p for p in usable if p["arm"] == "fixed_matched_prefill"]
        adaptive = [p for p in usable if p["arm"] == "adaptive"]
        fixed.sort(key=lambda p: float(p[key]))
        fixed_matched.sort(key=lambda p: float(p[key]))
        adaptive.sort(key=lambda p: float(p[key]))
        fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=160)
        series = (
            (fixed, "o", "-", "Fixed Depth (ρ = 0)", "#1f4e79"),
            (
                fixed_matched,
                "^",
                "-.",
                "Fixed Decode (matched prefill)",
                "#2e7d32",
            ),
            (adaptive, "s", "--", "Adaptive Exit", "#c45c26"),
        )
    for group, marker, linestyle, label, color in series:
        if not group:
            continue
        xs = _x_values(group, spec)
        if xs is None:
            continue
        ax.errorbar(
            xs,
            [p["quality"] for p in group],
            yerr=_yerr(group, ci_scale),
            marker=marker,
            linestyle=linestyle,
            label=label,
            color=color,
            capsize=3,
            elinewidth=1,
        )
    ax.set_xlabel(_xlabel(usable, x_axis))
    metrics = {p.get("metric") for p in usable}
    if metrics == {"exact_match"}:
        score_name = "Exact match"
    elif metrics == {"math_verify"}:
        score_name = "MATH math_verify"
    else:
        score_name = "Score"
    if paired_reference == "best" and abs(ci_scale - 1.96) < 0.02:
        ylabel = f"{score_name} (paired 95% CI vs best decode depth)"
    elif paired_reference is not None and abs(ci_scale - 1.96) < 0.02:
        ylabel = f"{score_name} (paired 95% CI vs decode {paired_reference})"
    elif abs(ci_scale - 1.96) < 0.02:
        ylabel = "Quality (95% CI)"
    elif abs(ci_scale - 1.0) < 0.02:
        ylabel = r"Quality ($\pm$1 SE)"
    else:
        ylabel = f"Quality (±{ci_scale:g} SE)"
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    print(f"wrote {out}")
    print(f"wrote {out.with_suffix('.png')}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--task", default="gsm8k")
    p.add_argument(
        "--tasks",
        default=None,
        help="Comma-separated tasks on one figure. 'math' is the sample-weighted "
        "pool of every minerva_math_* block.",
    )
    p.add_argument(
        "--metric",
        default=None,
        help="lm-eval metric key prefix. Default: exact_match for GSM8K, "
        "math_verify for MATH.",
    )
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--title", default=None)
    p.add_argument(
        "--ci-scale",
        type=float,
        default=1.96,
        help="multiply lm-eval stderr by this for vertical bars (1.96 ≈ 95% CI)",
    )
    p.add_argument(
        "--x-axis",
        choices=("decode", "mlp", "attn", "all"),
        default="decode",
        help="decode recurrence (default), total MLP/attn token-steps, or all three",
    )
    p.add_argument(
        "--paired-reference",
        default=None,
        help="decode depth whose logged per-problem scores define the paired CI, "
        "or 'best' for each task's highest-accuracy logged depth. "
        "Depths without logged samples are omitted.",
    )
    args = p.parse_args()

    task_names = [part.strip() for part in args.tasks.split(",") if part.strip()] if args.tasks else [args.task]
    points: List[Dict[str, Any]] = []
    for task_name in task_names:
        points.extend(
            load_points(args.results_dir, task_name, default_metric(task_name, args.metric))
        )
    if not points:
        metric_label = args.metric or ",".join(
            default_metric(name) for name in task_names
        )
        raise SystemExit(
            f"No plottable points in {args.results_dir} for {', '.join(task_names)}/{metric_label}"
        )
    paired_label = None
    if args.paired_reference is not None:
        if args.paired_reference == "best":
            reference_depth = None
            paired_label = "best"
        else:
            try:
                reference_depth = int(args.paired_reference)
            except ValueError:
                raise SystemExit("--paired-reference must be a decode depth or 'best'")
            paired_label = str(reference_depth)
        points = attach_paired_stderr(
            points, args.results_dir, args.metric, reference_depth
        )
        if not points:
            raise SystemExit("no logged samples for a paired confidence interval")

    table = args.results_dir / "pareto_points.json"
    table.write_text(json.dumps(points, indent=2))
    print(f"wrote {table} ({len(points)} points)")

    out = args.out or (args.results_dir / f"pareto_{'_'.join(task_names)}.pdf")
    axes = tuple(X_AXES) if args.x_axis == "all" else (args.x_axis,)
    by_task = len(task_names) > 1
    for axis in axes:
        spec = X_AXES[axis]
        if args.x_axis == "all":
            axis_out = out.with_name(f"{out.stem}{spec['suffix']}{out.suffix}")
        else:
            axis_out = out
        title = args.title or (
            f"{', '.join(_TASK_STYLE.get(name, ('', '', name))[2] for name in task_names)}: {spec['title']}"
            if by_task
            else f"{args.task}: {spec['title']}"
        )
        plot(
            points,
            axis_out,
            title,
            ci_scale=args.ci_scale,
            x_axis=axis,
            by_task=by_task,
            paired_reference=paired_label,
        )


if __name__ == "__main__":
    main()
