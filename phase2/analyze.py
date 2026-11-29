"""Phase-2 analysis: per-stage checks and the results/phase2 CSV tables.

    python -m phase2.analyze stage0 <run_dir>
    python -m phase2.analyze tables            # all stages under $P2_RUNS -> results/phase2/
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from phase2 import settings

KEY = ("target", "dataset_regime", "prompt_mode", "budget", "frames", "block_size", "batch_size")


def load_rows(run_dir: Path, keep_tokens=True) -> list:
    rows = []
    for path in sorted((run_dir / "rows").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not keep_tokens:
                row.pop("token_ids", None)
                row.pop("text", None)
            rows.append(row)
    return rows


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def letter(text):
    match = re.search(r"\b([A-D])\b", text or "")
    return match.group(1) if match else None


# --------------------------------------------------------------------------- stage 0

def stage0(run_dir: Path) -> dict:
    rows = [r for r in load_rows(run_dir) if r.get("status") == "complete"]
    failed = [r for r in load_rows(run_dir, keep_tokens=False) if r.get("status") != "complete"]
    by = defaultdict(dict)
    for r in rows:
        by[(r["target"], r["method"], r["cell_id"])][(r["sample_id"], r["repeat"])] = r
    report = {"smoke": [], "batch_check": [], "gate": [], "failures": len(failed),
              "failure_examples": [{k: f.get(k) for k in ("job_id", "cell_id", "status", "error")}
                                   for f in failed[:12]]}
    targets = sorted({r["target"] for r in rows})
    for target in targets:
        ar_cells = {cid: v for (t, m, cid), v in by.items() if t == target and m == "ar"}
        for (t, m, cid), sd in sorted(by.items()):
            if t != target or m == "ar" or not cid.endswith(".smoke"):
                continue
            ar = ar_cells.get(cid, {})
            pairs = [(ar[k], sd[k]) for k in sd if k in ar]
            exact = sum(1 for a, s in pairs if a["token_ids"] == s["token_ids"])
            prefix = [common_prefix(a["token_ids"], s["token_ids"]) / max(1, len(a["token_ids"]))
                      for a, s in pairs]
            rounds = sum(s.get("draft_rounds") or 0 for s in sd.values())
            accepted = sum(s.get("accepted_draft_tokens") or 0 for s in sd.values())
            report["smoke"].append({
                "target": target, "method": m, "cell": cid, "pairs": len(pairs), "exact": exact,
                "mean_common_prefix_fraction": mean(prefix),
                "tau_plus_1": (1 + accepted / rounds) if rounds else None,
                "ar_ms": mean([a["e2e_ms"] for a, _ in pairs]), "sd_ms": mean([s["e2e_ms"] for _, s in pairs]),
                "visual_tokens": mean([s["visual_tokens"] for s in sd.values()]),
            })
        # BS=4 batch rows vs the BS=1 smoke rows of the same method and samples.
        for (t, m, cid), batch in sorted(by.items()):
            if t != target or not cid.endswith(".bscheck"):
                continue
            single = by.get((t, m, "coco_long_form.long_desc.v1024.f1.bs1.smoke"), {})
            ar_single = by.get((t, "ar", "coco_long_form.long_desc.v1024.f1.bs1.smoke"), {})
            same = vs_ar = n = 0
            for (sid, rep), row in batch.items():
                base = single.get((sid, 0))
                ref = ar_single.get((sid, 0))
                if base is None:
                    continue
                n += 1
                same += int(base["token_ids"] == row["token_ids"])
                vs_ar += int(ref is not None and ref["token_ids"] == row["token_ids"])
            summary = next(iter(batch.values())).get("batch_summary") or {}
            rounds = summary.get("draft_rounds") or 0
            report["batch_check"].append({
                "target": target, "method": m, "n": n, "bs4_equals_bs1": same, "bs4_equals_ar_bs1": vs_ar,
                "tau_plus_1": (1 + summary.get("accepted_draft_tokens", 0) / rounds) if rounds else None,
                "throughput_tok_s": sum(r["output_tokens"] for r in batch.values())
                / (next(iter(batch.values()))["batch_wall_ms"] / 1000.0)})
    gate = defaultdict(list)
    for r in rows:
        if r["cell_id"].endswith(".gate"):
            gate[r["method"]].append(r)
    if "ar" in gate and len(gate) > 1:
        ar_render = mean([r["renderer_ms"] for r in gate["ar"]])
        for method, values in gate.items():
            if method == "ar":
                continue
            sd_render = mean([r["renderer_ms"] for r in values])
            report["gate"].append({
                "method": method, "n_ar": len(gate["ar"]), "n_sd": len(values),
                "ar_prefill_renderer_ms": ar_render, "sd_prefill_renderer_ms": sd_render,
                "relative_gap": abs(ar_render - sd_render) / ar_render if ar_render else None,
                "pass_lt_5pct": bool(ar_render and abs(ar_render - sd_render) / ar_render < 0.05),
                "ar_ttft_ms": mean([r["ttft_ms"] for r in gate["ar"]]),
                "sd_ttft_ms": mean([r["ttft_ms"] for r in values]),
                "speedup_e2e": sum(r["e2e_ms"] for r in gate["ar"]) / sum(r["e2e_ms"] for r in values),
                "visual_tokens": mean([r["visual_tokens"] for r in values])})
    out = run_dir / "stage0_report.json"
    out.write_text(json.dumps(report, indent=1))
    return report


def common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    if args[0] == "stage0":
        print(json.dumps(stage0(Path(args[1])), indent=1))
        return 0
    raise SystemExit("unknown command %s" % args[0])


if __name__ == "__main__":
    sys.exit(main())
