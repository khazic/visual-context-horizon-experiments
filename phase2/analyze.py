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
    # BS=1 parity: patched adapter vs the unmodified upstream adapter, same requests.
    report["parity"] = []
    for (t, m, cid), base in sorted(by.items()):
        if not cid.endswith(".orig"):
            continue
        patched = by.get((t, m, cid[:-len(".orig")]), {})
        keys = [k for k in base if k in patched]
        report["parity"].append({
            "target": t, "method": m, "cell": cid, "n": len(keys),
            "token_identical": sum(int(base[k]["token_ids"] == patched[k]["token_ids"]) for k in keys),
            "rounds_identical": sum(int(base[k].get("draft_rounds") == patched[k].get("draft_rounds")) for k in keys)})
    # Control: AR at BS=4 vs AR at BS=1 (BF16 batch-shape effect without any drafter).
    report["ar_batch_control"] = []
    for (t, m, cid), batch in sorted(by.items()):
        if m != "ar" or not cid.endswith(".bscheck"):
            continue
        single = by.get((t, "ar", "coco_long_form.long_desc.v1024.f1.bs1.smoke"), {})
        keys = [k for k in batch if (k[0], 0) in single]
        report["ar_batch_control"].append({"target": t, "n": len(keys), "bs4_equals_bs1": sum(
            int(batch[k]["token_ids"] == single[(k[0], 0)]["token_ids"]) for k in keys)})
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


# --------------------------------------------------------------------------- tables

NEW_COLUMNS = ["target_family", "tp_size", "method", "target_model", "drafter_repo", "drafter_rev",
               "dataset_regime", "prompt_mode", "block_size", "batch_size", "n_images_or_frames",
               "actual_visual_tokens_mean", "kv_preemption_count", "tpot_ms", "throughput_total_tok_s",
               "oom_or_cap_flag"]
PHASE1_COLUMNS = ["task", "budget", "horizon", "domain", "visual_tokens_min", "visual_tokens_mean",
                  "visual_tokens_max", "token_exact_fraction", "n", "ar_seconds", "sd_seconds", "ar_mean_ms",
                  "sd_mean_ms", "speedup", "ci95_low", "ci95_high", "ar_quality", "sd_quality",
                  "ar_quality_delta_vs_highest"]
EXTRA_COLUMNS = ["stage", "frames", "tau_plus_1", "ar_lambda_ms", "sd_lambda_v_ms", "ar_ttft_ms", "sd_ttft_ms",
                 "ar_renderer_ms", "sd_renderer_ms", "ar_output_tokens_mean", "sd_output_tokens_mean",
                 "ar_throughput_tok_s", "sd_throughput_tok_s", "ar_p95_latency_ms", "sd_p95_latency_ms",
                 "ar_tpot_ms", "target_kv_pool_blocks", "max_scheduler_kv_usage_fraction",
                 "worker_peak_reserved_bytes", "ar_kv_preemption_count", "error"]


def bootstrap(pairs, field, seed=42, draws=2000):
    clusters = defaultdict(list)
    for a, s in pairs:
        clusters[a["sample_id"]].append((a[field], s[field]))
    keys = sorted(clusters)
    if len(keys) < 2:
        return None, None
    rng = random.Random(seed)
    ratios = []
    for _ in range(draws):
        ar = sd = 0.0
        for _ in keys:
            for x, y in clusters[keys[rng.randrange(len(keys))]]:
                ar += x
                sd += y
        if sd > 0:
            ratios.append(ar / sd)
    ratios.sort()
    return ratios[int(0.025 * len(ratios))], ratios[int(0.975 * len(ratios)) - 1]


def quality(rows, mode):
    if mode not in ("native_qa", "native_mcq"):
        return None
    scored = [int(letter(r.get("text")) == str(r.get("answer", "")).strip()[:1]) for r in rows
              if r.get("answer") is not None]
    return mean(scored) if scored else None


def attach_answers(rows, manifest):
    answers = {}
    for samples in manifest["samples"].values():
        for s in samples:
            answers[s["id"]] = s.get("answer")
    for r in rows:
        sid = str(r.get("sample_id", "")).split("#")[0]
        r["answer"] = answers.get(sid)


def p95(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, int(math.ceil(0.95 * len(values))) - 1)]


def bs1_summary(rows):
    out = []
    ar_key = ("target", "dataset_regime", "prompt_mode", "budget", "frames", "batch_size")
    ar_by_base = defaultdict(dict)
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[tuple(r.get(k) for k in KEY)][r["method"]].append(r)
        if r.get("method") == "ar" and r.get("status") == "complete":
            ar_by_base[tuple(r.get(k) for k in ar_key)][(r["sample_id"], r["repeat"])] = r
    for key, methods in sorted(groups.items(), key=lambda kv: str(kv[0])):
        base = dict(zip(KEY, key))
        ar = ar_by_base.get(tuple(base[k] for k in ar_key), {})
        for method, values in sorted(methods.items()):
            if method == "ar":
                continue
            good = [r for r in values if r.get("status") == "complete"]
            bad = [r for r in values if r.get("status") != "complete"]
            pairs = [(ar[(r["sample_id"], r["repeat"])], r) for r in good if (r["sample_id"], r["repeat"]) in ar]
            first = good[0] if good else (values[0] if values else {})
            for domain, field in (("request", "e2e_ms"), ("decode", "decode_ms")):
                usable = [(a, s) for a, s in pairs if a.get(field) is not None and s.get(field) is not None]
                row = {k: first.get(k) for k in NEW_COLUMNS if k in first}
                row.update(base)
                row.update(stage=first.get("stage"), domain=domain, task=base["dataset_regime"],
                           method=method, n=len(usable), horizon=None,
                           oom_or_cap_flag=bool(bad) and any(b.get("oom_or_cap_flag") for b in bad),
                           error=(bad[0].get("error") if bad else None))
                if usable:
                    ar_sum = sum(a[field] for a, _ in usable)
                    sd_sum = sum(s[field] for _, s in usable)
                    lo, hi = bootstrap(usable, field)
                    vis = [s["visual_tokens"] for _, s in usable]
                    rounds = sum(s.get("draft_rounds") or 0 for _, s in usable)
                    accepted = sum(s.get("accepted_draft_tokens") or 0 for _, s in usable)
                    row.update(
                        visual_tokens_min=min(vis), visual_tokens_mean=mean(vis), visual_tokens_max=max(vis),
                        actual_visual_tokens_mean=mean(vis),
                        token_exact_fraction=mean([int(a["token_ids"] == s["token_ids"]) for a, s in usable]),
                        ar_seconds=ar_sum / 1000.0, sd_seconds=sd_sum / 1000.0,
                        ar_mean_ms=ar_sum / len(usable), sd_mean_ms=sd_sum / len(usable),
                        speedup=ar_sum / sd_sum if sd_sum else None, ci95_low=lo, ci95_high=hi,
                        tau_plus_1=(1 + accepted / rounds) if rounds else None,
                        ar_lambda_ms=mean([a["decode_ms"] / (a["output_tokens"] - 1) for a, _ in usable
                                           if a.get("decode_ms") and a["output_tokens"] > 1]),
                        sd_lambda_v_ms=mean([s["decode_ms"] / s["draft_rounds"] for _, s in usable
                                             if s.get("decode_ms") and s.get("draft_rounds")]),
                        ar_ttft_ms=mean([a["ttft_ms"] for a, _ in usable]),
                        sd_ttft_ms=mean([s["ttft_ms"] for _, s in usable]),
                        ar_renderer_ms=mean([a.get("renderer_ms") for a, _ in usable]),
                        sd_renderer_ms=mean([s.get("renderer_ms") for _, s in usable]),
                        ar_output_tokens_mean=mean([a["output_tokens"] for a, _ in usable]),
                        sd_output_tokens_mean=mean([s["output_tokens"] for _, s in usable]),
                        tpot_ms=mean([s.get("tpot_ms") for _, s in usable]),
                        ar_tpot_ms=mean([a.get("tpot_ms") for a, _ in usable]),
                        kv_preemption_count=sum(s.get("kv_preemption_count") or 0 for _, s in usable),
                        max_scheduler_kv_usage_fraction=max((s.get("max_scheduler_kv_usage_fraction") or 0)
                                                            for _, s in usable),
                        worker_peak_reserved_bytes=max((s.get("worker_peak_reserved_bytes") or 0)
                                                       for _, s in usable),
                        target_kv_pool_blocks=first.get("target_kv_pool_blocks"),
                        ar_quality=quality([a for a, _ in usable], base["prompt_mode"]),
                        sd_quality=quality([s for _, s in usable], base["prompt_mode"]))
                out.append(row)
    return out


def bs_summary(rows):
    """Stage-2 rows: one batch per (cell, repeat); throughput = output tokens / batch wall."""
    out = []
    batches = defaultdict(list)
    for r in rows:
        batches[(r["target"], r["method"], r["dataset_regime"], r["prompt_mode"], r["budget"], r["frames"],
                 r["block_size"], r["batch_size"])].append(r)
    agg = {}
    for key, values in batches.items():
        good = [r for r in values if r.get("status") == "complete"]
        bad = [r for r in values if r.get("status") != "complete"]
        reps = defaultdict(list)
        for r in good:
            reps[r["repeat"]].append(r)
        batched = bool(good and good[0].get("batch_summary"))
        if batched:
            thr = [sum(x["output_tokens"] for x in rs) / (rs[0]["batch_wall_ms"] / 1000.0) for rs in reps.values()]
            summaries = [rs[0].get("batch_summary") or {} for rs in reps.values()]
            rounds = sum(s.get("draft_rounds") or 0 for s in summaries)
            accepted = sum(s.get("accepted_draft_tokens") or 0 for s in summaries)
            preempt = max((s.get("kv_preemption_count") or 0) for s in summaries) if summaries else None
            kv_max = max((s.get("max_scheduler_kv_usage_fraction") or 0) for s in summaries) if summaries else None
        else:
            thr = [sum(x["output_tokens"] for x in rs) / (sum(x["batch_wall_ms"] for x in rs) / 1000.0)
                   for rs in reps.values() if sum(x["batch_wall_ms"] for x in rs) > 0]
            rounds = sum(x.get("draft_rounds") or 0 for x in good)
            accepted = sum(x.get("accepted_draft_tokens") or 0 for x in good)
            preempt = max((sum(x.get("kv_preemption_count") or 0 for x in rs) for rs in reps.values()), default=None)
            kv_vals = [x.get("max_scheduler_kv_usage_fraction") for x in good
                       if x.get("max_scheduler_kv_usage_fraction") is not None]
            kv_max = max(kv_vals) if kv_vals else None
        agg[key] = {
            "first": good[0] if good else (values[0] if values else {}), "bad": bad, "n": len(good),
            "throughput": mean(thr), "p95": p95([r.get("e2e_ms") for r in good]),
            "tpot": mean([r.get("tpot_ms") for r in good]),
            "tau": (1 + accepted / rounds) if rounds else None,
            "preempt": preempt,
            "kv_max": kv_max,
            "peak": max((r.get("worker_peak_reserved_bytes") or 0) for r in good) if good else None,
            "blocks": good[0].get("target_kv_pool_blocks") if good else None,
            "vis": mean([r["visual_tokens"] for r in good]),
            "out_tokens": mean([r["output_tokens"] for r in good]),
        }
    for key, value in sorted(agg.items(), key=lambda kv: str(kv[0])):
        target, method, regime, mode, budget, frames, block, bs = key
        ar = agg.get((target, "ar", regime, mode, budget, frames, block if method == "ar" else 8, bs)) or \
            agg.get((target, "ar", regime, mode, budget, frames, 8, bs))
        first = value["first"]
        row = {k: first.get(k) for k in NEW_COLUMNS if k in first}
        row.update(stage=first.get("stage"), domain="batch_throughput", task=regime, dataset_regime=regime,
                   prompt_mode=mode, budget=budget, frames=frames, block_size=block, batch_size=bs,
                   method=method, target=target, n=value["n"],
                   throughput_total_tok_s=value["throughput"], tpot_ms=value["tpot"],
                   sd_p95_latency_ms=value["p95"], tau_plus_1=value["tau"],
                   kv_preemption_count=value["preempt"], max_scheduler_kv_usage_fraction=value["kv_max"],
                   worker_peak_reserved_bytes=value["peak"], target_kv_pool_blocks=value["blocks"],
                   actual_visual_tokens_mean=value["vis"], visual_tokens_mean=value["vis"],
                   sd_output_tokens_mean=value["out_tokens"], sd_throughput_tok_s=value["throughput"],
                   oom_or_cap_flag=bool(value["bad"]) or value["n"] == 0,
                   error=(value["bad"][0].get("error") if value["bad"] else None))
        if ar and ar["throughput"] and value["throughput"]:
            row.update(speedup=value["throughput"] / ar["throughput"], ar_throughput_tok_s=ar["throughput"],
                       ar_p95_latency_ms=ar["p95"], ar_tpot_ms=ar["tpot"], ar_kv_preemption_count=ar["preempt"],
                       ar_output_tokens_mean=ar["out_tokens"])
        out.append(row)
    return out


def write_csv(path: Path, rows: list, columns: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def decomposition(rows, diag_rows):
    """Per (cell, method): TTFT / decode split, per-step cost, tau; diagnostic verify vs draft split."""
    out = []
    groups = defaultdict(list)
    for r in rows:
        if r.get("status") == "complete" and int(r.get("batch_size") or 1) == 1:
            groups[tuple(r.get(k) for k in KEY) + (r["method"],)].append(r)
    diag = defaultdict(list)
    for r in diag_rows:
        if r.get("status") == "complete" and r.get("stage_timers_ms"):
            diag[tuple(r.get(k) for k in KEY) + (r["method"],)].append(r)
    for key in sorted(set(groups) | set(diag), key=str):
        values = groups.get(key, [])
        row = dict(zip(KEY + ("method",), key))
        row["n"] = len(values)
        if values:
            rounds = sum(v.get("draft_rounds") or 0 for v in values)
            accepted = sum(v.get("accepted_draft_tokens") or 0 for v in values)
            row.update(
                target_family=values[0]["target_family"], visual_tokens_mean=mean([v["visual_tokens"] for v in values]),
                ttft_ms=mean([v["ttft_ms"] for v in values]), decode_ms=mean([v["decode_ms"] for v in values]),
                e2e_ms=mean([v["e2e_ms"] for v in values]), renderer_ms=mean([v.get("renderer_ms") for v in values]),
                output_tokens=mean([v["output_tokens"] for v in values]),
                step_ms=mean([(v["decode_ms"] / v["draft_rounds"]) if v.get("draft_rounds")
                              else (v["decode_ms"] / (v["output_tokens"] - 1) if v["output_tokens"] > 1 else None)
                              for v in values if v.get("decode_ms")]),
                tau_plus_1=(1 + accepted / rounds) if rounds else (1.0 if key[-1] == "ar" else None),
                draft_rounds_mean=(rounds / len(values)) if rounds else None)
        dvals = diag.get(key, [])
        if dvals:
            def per_round(label):
                total = []
                for v in dvals:
                    timers = v["stage_timers_ms"]
                    calls = timers.get("target_forward") or []
                    steps = max(1, len(calls) - 1)
                    total.append(sum(timers.get(label) or []) / steps)
                return mean(total)

            def later_forward(v):
                calls = v["stage_timers_ms"].get("target_forward") or []
                return (sum(calls[1:]) / max(1, len(calls) - 1)) if len(calls) > 1 else None

            row.update(
                diag_n=len(dvals),
                diag_vision_encoder_ms=mean([sum(v["stage_timers_ms"].get("vision_encoder") or []) for v in dvals]),
                diag_initial_target_forward_ms=mean([(v["stage_timers_ms"].get("target_forward") or [None])[0]
                                                     for v in dvals]),
                diag_target_verify_ms_per_step=mean([later_forward(v) for v in dvals]),
                diag_draft_proposer_ms_per_step=per_round("draft_proposer"),
                diag_draft_forward_ms_per_step=per_round("draft_forward"),
                diag_draft_context_kv_ms_per_step=per_round("draft_context_kv"),
                diag_selector_or_sampler_ms_per_step=per_round("draft_sample_or_selector"),
                diag_target_sampler_ms_per_step=per_round("sampler"),
                diag_target_lm_head_ms_per_step=per_round("target_lm_head"))
            verify = row.get("diag_target_verify_ms_per_step") or 0
            draft = row.get("diag_draft_proposer_ms_per_step") or 0
            if verify + draft:
                row["diag_draft_share_of_step"] = draft / (verify + draft)
        out.append(row)
    return out


def diagnostic_stages(diag_rows):
    out = []
    for v in diag_rows:
        timers = v.get("stage_timers_ms")
        if v.get("status") != "complete" or not timers:
            continue
        forward = timers.get("target_forward") or []
        out.append({
            "target": v["target"], "method": v["method"], "arm": v.get("arm"), "dataset_regime": v["dataset_regime"],
            "prompt_mode": v["prompt_mode"], "visual_budget": v["budget"], "frames": v["frames"],
            "sample_id": v["sample_id"], "repeat": v["repeat"], "visual_tokens": v["visual_tokens"],
            "renderer_and_mm_prepare_ms": v.get("renderer_ms"),
            "vision_encoder_ms": sum(timers.get("vision_encoder") or []),
            "initial_target_forward_ms": forward[0] if forward else None,
            "later_target_forwards_ms": sum(forward[1:]), "target_forward_calls": len(forward),
            "sampler_ms": sum(timers.get("sampler") or []), "target_lm_head_ms": sum(timers.get("target_lm_head") or []),
            "draft_proposer_inclusive_ms": sum(timers.get("draft_proposer") or []),
            "draft_context_kv_ms": sum(timers.get("draft_context_kv") or []),
            "draft_forward_ms": sum(timers.get("draft_forward") or []),
            "draft_sample_or_selector_ms": sum(timers.get("draft_sample_or_selector") or []),
            "runner_preprocess_inclusive_ms": sum(timers.get("runner_preprocess_inclusive") or []),
            "target_kv_pool_blocks": v.get("target_kv_pool_blocks"),
            "max_scheduler_kv_usage_fraction": v.get("max_scheduler_kv_usage_fraction"),
            "worker_peak_reserved_bytes": v.get("worker_peak_reserved_bytes"),
            "output_tokens": v["output_tokens"], "draft_rounds": v.get("draft_rounds"),
            "accepted_draft_tokens": v.get("accepted_draft_tokens"), "e2e_ms": v["e2e_ms"]})
    return out


def conf_ablation_summary(rows):
    """Stage-3 DSpark confidence-scheduled verification ablation (async_scheduling=False)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["target"], r["method"], r.get("dspark_conf_threshold"), r["dataset_regime"], r["prompt_mode"],
                r["budget"], r["frames"], r["batch_size"])].append(r)
    agg = {}
    for key, values in groups.items():
        good = [r for r in values if r.get("status") == "complete"]
        reps = defaultdict(list)
        for r in good:
            reps[r["repeat"]].append(r)
        batched = bool(good and good[0].get("batch_summary"))
        if batched:
            thr = [sum(x["output_tokens"] for x in rs) / (rs[0]["batch_wall_ms"] / 1000.0) for rs in reps.values()]
            summaries = [rs[0].get("batch_summary") or {} for rs in reps.values()]
            rounds = sum(s.get("draft_rounds") or 0 for s in summaries)
            accepted = sum(s.get("accepted_draft_tokens") or 0 for s in summaries)
        else:
            thr = [sum(x["output_tokens"] for x in rs) / (sum(x["batch_wall_ms"] for x in rs) / 1000.0)
                   for rs in reps.values() if sum(x["batch_wall_ms"] for x in rs) > 0]
            rounds = sum(x.get("draft_rounds") or 0 for x in good)
            accepted = sum(x.get("accepted_draft_tokens") or 0 for x in good)
        stats = good[-1].get("dspark_conf_stats_cumulative") if good else None
        kept_frac = (stats["kept"] / stats["proposed"]) if stats and stats.get("proposed") else None
        agg[key] = {
            "n": len(good), "throughput": mean(thr), "e2e_ms": mean([r.get("e2e_ms") for r in good]),
            "tpot_ms": mean([r.get("tpot_ms") for r in good]),
            "tau_plus_1": (1 + accepted / rounds) if rounds else None,
            "kept_draft_fraction": kept_frac,
            "mean_kept_tokens": (stats["kept"] / stats["rounds"]) if stats and stats.get("rounds") else None,
        }
    out = []
    for key, val in sorted(agg.items(), key=lambda kv: str(kv[0])):
        target, method, thresh, regime, mode, budget, frames, bs = key
        ar = agg.get((target, "ar", None, regime, mode, budget, frames, bs))
        row = {
            "target": target, "method": method,
            "dspark_conf_threshold": "off" if thresh is None else thresh,
            "dataset_regime": regime, "prompt_mode": mode, "budget": budget, "frames": frames, "batch_size": bs,
            "n": val["n"], "throughput_total_tok_s": val["throughput"], "e2e_ms": val["e2e_ms"],
            "tpot_ms": val["tpot_ms"], "tau_plus_1": val["tau_plus_1"],
            "kept_draft_fraction": val["kept_draft_fraction"], "mean_kept_tokens": val["mean_kept_tokens"],
            "ar_throughput_tok_s": ar["throughput"] if ar else None,
            "speedup_vs_sync_ar": (val["throughput"] / ar["throughput"]) if ar and ar["throughput"] and val["throughput"] else None,
        }
        out.append(row)
    return out


def tables() -> dict:
    runs = settings.runs_root()
    manifest = json.loads((runs / "manifest.json").read_text())
    stage_rows = defaultdict(list)
    for run_dir in sorted(p for p in runs.iterdir() if (p / "rows").is_dir()):
        rows = load_rows(run_dir)
        attach_answers(rows, manifest)
        stage_rows[run_dir.name] = rows
    bs1 = [r for name in ("stage1a", "stage1b") for r in stage_rows.get(name, [])]
    bs = [r for name in ("stage2a", "stage2b") for r in stage_rows.get(name, [])]
    diag = [r for name, rows in stage_rows.items() if name.startswith("stage3") for r in rows
            if r.get("stage_timers_ms")]
    sweep = [r for name, rows in stage_rows.items() if name.startswith("stage3") for r in rows
             if any(tok in str(r.get("job_id", "")) for tok in ("_bsweep", "_ar_hv", "_ar_hbs"))]
    conf = [r for name, rows in stage_rows.items() if name.startswith("stage3") for r in rows
            if "_conf_" in str(r.get("job_id", ""))]
    results = settings.results_root()
    columns = PHASE1_COLUMNS + NEW_COLUMNS + EXTRA_COLUMNS
    summary = bs1_summary(bs1) + bs_summary(bs)
    write_csv(results / "summary.csv", summary, ["target"] + columns)
    dec = decomposition(bs1, diag)
    write_csv(results / "decomposition.csv", dec, sorted({k for r in dec for k in r}, key=lambda k: (
        k not in KEY + ("method",), k)))
    stages = diagnostic_stages(diag)
    if stages:
        write_csv(results / "diagnostic_stages.csv", stages, list(stages[0]))
    if sweep:
        rows = bs1_summary([r for r in sweep if int(r.get("batch_size") or 1) == 1]) + \
            bs_summary([r for r in sweep if int(r.get("batch_size") or 1) > 1])
        write_csv(results / "block_sweep.csv", rows, ["target"] + columns)
    conf_rows = conf_ablation_summary(conf) if conf else []
    if conf_rows:
        write_csv(results / "dspark_conf_ablation.csv", conf_rows, list(conf_rows[0]))
    return {"summary_rows": len(summary), "decomposition_rows": len(dec), "diagnostic_rows": len(stages),
            "block_sweep_rows": len(sweep), "conf_ablation_rows": len(conf_rows)}


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    if args[0] == "stage0":
        print(json.dumps(stage0(Path(args[1])), indent=1))
        return 0
    if args[0] == "tables":
        print(json.dumps(tables(), indent=1))
        return 0
    raise SystemExit("unknown command %s" % args[0])


if __name__ == "__main__":
    sys.exit(main())
