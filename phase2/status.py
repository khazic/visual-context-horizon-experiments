"""Compute the five Go/No-Go lines for results/phase2/STATUS.md from the CSV tables.

    python -m phase2.status            # prints the lines and writes results/phase2/go_no_go.json
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict

from phase2 import settings

NAMES = {"qwen3vl_8b": "Qwen3-VL-8B (dense)", "qwen36_35b": "Qwen3.6-35B-A3B (hybrid MoE)"}
LONG = ("long_desc", "long_summary")


def read(name):
    path = settings.results_root() / name
    if not path.is_file():
        return []
    with open(path) as handle:
        return list(csv.DictReader(handle))


def f(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def v_star(summary, target, threshold, domain="request"):
    """Smallest budget where the drafter-median speedup over long-output regimes falls below threshold."""
    by_budget = defaultdict(list)
    for r in summary:
        if r["target"] != target or r["domain"] != domain or r["prompt_mode"] not in LONG or r["stage"] != "stage1":
            continue
        if f(r["speedup"]) is not None:
            by_budget[int(r["budget"])].append(f(r["speedup"]))
    curve = {b: sorted(v)[len(v) // 2] for b, v in sorted(by_budget.items())}
    for budget, value in curve.items():
        if value < threshold:
            return budget, curve
    return None, curve


def bs_star(summary, target):
    out = {}
    groups = defaultdict(dict)
    for r in summary:
        if r["target"] != target or r["domain"] != "batch_throughput" or r["method"] == "ar":
            continue
        groups[(r["dataset_regime"], int(r["budget"]), r["method"])][int(r["batch_size"])] = r
    for (regime, budget, method), rows in groups.items():
        star = None
        for bs in sorted(rows):
            r = rows[bs]
            if r["oom_or_cap_flag"] == "True" or f(r["speedup"]) is None or f(r["speedup"]) < 1.15:
                star = bs
                break
        out["%s@V%d/%s" % (regime, budget, method)] = star
    return out


def lambda_growth(summary, target):
    values = defaultdict(list)
    for r in summary:
        if (r["target"] == target and r["domain"] == "decode" and r["stage"] == "stage1"
                and r["prompt_mode"] in LONG and f(r["sd_lambda_v_ms"]) is not None):
            values[int(r["budget"])].append(f(r["sd_lambda_v_ms"]))
    curve = {b: sum(v) / len(v) for b, v in sorted(values.items())}
    lo = curve.get(1024)
    hi = curve.get(16384) or (curve[max(curve)] if curve else None)
    return curve, (hi / lo if lo and hi else None)


def density(summary, target, budget):
    out = {}
    for r in summary:
        if (r["target"] == target and r["domain"] == "decode" and r["stage"] == "stage1"
                and int(r["budget"]) == budget and r["prompt_mode"] in LONG):
            key = r["dataset_regime"]
            out.setdefault(key, {"tau": [], "lambda": []})
            if f(r["tau_plus_1"]) is not None:
                out[key]["tau"].append(f(r["tau_plus_1"]))
            if f(r["sd_lambda_v_ms"]) is not None:
                out[key]["lambda"].append(f(r["sd_lambda_v_ms"]))
    return {k: {"tau_plus_1": sum(v["tau"]) / len(v["tau"]) if v["tau"] else None,
                "sd_lambda_v_ms": sum(v["lambda"]) / len(v["lambda"]) if v["lambda"] else None}
            for k, v in out.items()}


def block_gain(sweep, target):
    out = {}
    groups = defaultdict(dict)
    for r in sweep:
        if r["target"] != target or r["domain"] not in ("request", "batch_throughput") or r["method"] == "ar":
            continue
        groups[(r["method"], r["domain"])][int(r["block_size"])] = f(r["speedup"])
    for (method, domain), by_block in groups.items():
        base = by_block.get(8)
        best_block, best = max(((b, s) for b, s in by_block.items() if s is not None), key=lambda x: x[1],
                               default=(None, None))
        out["%s/%s" % (method, "highV" if domain == "request" else "highBS")] = {
            "B*": best_block, "gain_vs_B8": (best / base - 1) if base and best else None, "curve": by_block}
    return out


def drafter_share(decomp, target):
    shares = [f(r.get("diag_draft_share_of_step")) for r in decomp
              if r.get("target") == target and r.get("method") != "ar" and f(r.get("diag_draft_share_of_step"))]
    return (sum(shares) / len(shares), max(shares)) if shares else (None, None)


def main() -> int:
    summary, sweep = read("summary.csv"), read("block_sweep.csv")
    decomp, prof = read("decomposition.csv"), read("profiler_breakdown.csv")
    data = {}
    for target in settings.TARGETS:
        v15, curve = v_star(summary, target, 1.5)
        v10, _ = v_star(summary, target, 1.0)
        d15, dcurve = v_star(summary, target, 1.5, "decode")
        lam_curve, lam_ratio = lambda_growth(summary, target)
        data[target] = {
            "v_star_1.5x_e2e": v15, "v_star_1.0x_e2e": v10, "v_star_1.5x_decode": d15,
            "e2e_median_curve": curve, "decode_median_curve": dcurve, "bs_star": bs_star(summary, target),
            "sd_lambda_v_curve": lam_curve, "sd_lambda_v_growth_1k_to_16k": lam_ratio,
            "density_4096": density(summary, target, 4096), "density_8192": density(summary, target, 8192),
            "block_gain": block_gain(sweep, target), "drafter_share_mean_max": drafter_share(decomp, target),
            "moe_share": [f(r.get("moe_share")) for r in prof if r.get("target") == target],
        }
    out = settings.results_root() / "go_no_go.json"
    out.write_text(json.dumps(data, indent=1, default=str))
    print(json.dumps(data, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
