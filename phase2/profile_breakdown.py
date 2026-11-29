"""Stage-3 profiler breakdown: bucket GPU kernel time of a few steady SD steps.

    python -m phase2.profile_breakdown <stage3 run dir>

vLLM's torch profiler (delay past prefill, 5 active engine steps) writes one
trace per worker under ``<run_dir>/profile/<job_id>/``.  Kernels are assigned to
buckets by name; the drafter share comes from the stage timers of the
diagnostic jobs, not from kernel names (the drafter reuses the same kernels).
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from phase2 import settings

BUCKETS = [
    ("linear_attn_gdn", re.compile(r"gated_delta|chunk_.*delta|fused_recurrent|gdn|causal_conv1d|fla_|"
                                   r"_fwd_kernel.*delta|solve_tril|chunk_scaled_dot_kkt|l2norm", re.I)),
    ("full_attn", re.compile(r"flash|fmha|attention|attn_fwd|paged|unified_attention|reshape_and_cache", re.I)),
    ("moe", re.compile(r"moe|expert|topk_softmax|fused_moe|align_block_size|grouped_topk|count_and_sort", re.I)),
    ("gemm", re.compile(r"gemm|cutlass|sm80_xmma|ampere_.*gemm|cublas|matmul|splitk|s16816|wgrad", re.I)),
    ("allreduce_comm", re.compile(r"nccl|all_reduce|allreduce|cross_device_reduce|custom_ar", re.I)),
    ("norm_rope_act", re.compile(r"rms_norm|layernorm|rotary|rope|silu|gelu|act_and_mul|softmax", re.I)),
    ("sampling_argmax", re.compile(r"argmax|sample|topk|sort|gather|rejection", re.I)),
]


def bucket(name: str) -> str:
    for label, pattern in BUCKETS:
        if pattern.search(name):
            return label
    return "other"


def load_trace(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return json.load(handle)


def breakdown(path: Path) -> dict:
    trace = load_trace(path)
    totals = defaultdict(float)
    count = 0
    for event in trace.get("traceEvents", []):
        if event.get("ph") != "X" or event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        totals[bucket(event.get("name", ""))] += float(event.get("dur", 0.0)) / 1000.0
        count += 1
    totals["kernels"] = count
    return totals


def main(argv=None) -> int:
    run_dir = Path((argv or sys.argv[1:])[0])
    rows = []
    for job_dir in sorted((run_dir / "profile").glob("*")):
        job_path = run_dir / "jobs" / ("%s.json" % job_dir.name)
        job = json.loads(job_path.read_text()) if job_path.is_file() else {}
        traces = sorted(job_dir.rglob("*.pt.trace.json*"))
        if not traces:
            continue
        merged = defaultdict(float)
        for trace in traces:
            for key, value in breakdown(trace).items():
                merged[key] += value
        steps = int(job.get("profile_active", 5))
        ranks = max(1, len(traces))
        row = {"job_id": job_dir.name, "target": job.get("target"), "method": job.get("method"),
               "block_size": int(job.get("spec_k", 7)) + 1, "batch_size": job.get("max_num_seqs"),
               "cell": (job.get("cells") or [{}])[0].get("cell_id"), "traces": len(traces), "steps": steps}
        kernel_total = sum(v for k, v in merged.items() if k != "kernels")
        for label, _ in BUCKETS + [("other", None)]:
            row["%s_ms_per_step" % label] = merged.get(label, 0.0) / steps / ranks
            row["%s_share" % label] = merged.get(label, 0.0) / kernel_total if kernel_total else None
        row["kernel_ms_per_step"] = kernel_total / steps / ranks
        rows.append(row)
    if rows:
        out = settings.results_root() / "profiler_breakdown.csv"
        existing = []
        if out.is_file():
            with open(out) as handle:
                existing = [r for r in csv.DictReader(handle) if r["job_id"] not in {x["job_id"] for x in rows}]
        columns = list(rows[0])
        with open(out, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in existing + rows:
                writer.writerow(row)
    print(json.dumps({"profiled_jobs": len(rows)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
