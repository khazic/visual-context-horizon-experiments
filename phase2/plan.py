"""Build the lanes (GPU sets + job lists) of one Phase-2 stage.

    python -m phase2.plan <stage> <run_dir>

Stages: stage0, stage1a (Target A), stage1b (Target B), stage2a, stage2b,
stage3a, stage3b.  Each lane file is ``<run_dir>/lanes/<lane_id>.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from phase2 import settings

A, B = "qwen3vl_8b", "qwen36_35b"


def exports() -> dict:
    return json.loads((settings.assets_root() / "exports" / "exports.json").read_text())


def job(stage, target, method, gpus, cells, *, tag="", spec_k=None, max_num_seqs=1, **extra):
    k = settings.PROTOCOL["spec_tokens"] if spec_k is None else spec_k
    jid = "%s_%s_%s%s" % (stage, "A" if target == A else "B", method, tag)
    out = {"job_id": jid, "stage": stage, "target": target, "method": method, "gpus": gpus,
           "spec_k": k, "max_num_seqs": max_num_seqs, "cells": cells}
    if method != "ar":
        entry = exports()[target][method]
        out.update(draft=entry["path"], drafter_repo=entry["repo"], drafter_rev=entry["revision"])
    out.update(extra)
    return out


def cell(task, mode, budget, frames=1, n=None, repeats=None, pool=None, batch_size=1, warmup="full", suffix=""):
    cid = "%s.%s.v%d.f%d.bs%d%s" % (task, mode, budget, frames, batch_size, suffix)
    out = {"cell_id": cid, "task": task, "prompt_mode": mode, "budget": budget, "frames": frames,
           "batch_size": batch_size, "warmup": warmup}
    if n is not None:
        out["n"] = n
    if repeats is not None:
        out["repeats"] = repeats
    if pool:
        out["pool"] = pool
    return out


def stage1_cells() -> list:
    cells = []
    for (task, mode), spec in settings.STAGE1.items():
        for budget in spec["budgets"]:
            frames = (spec.get("frames") or {}).get(budget, 1)
            cells.append(cell(task, mode, budget, frames))
    return cells


def cost(c) -> float:
    """Rough relative cost: long outputs dominate; prefill grows with the budget."""
    long = 0.15 if c["prompt_mode"] in ("native_qa", "native_mcq") else 1.0
    return long * (1.0 + c["budget"] / 8192.0)


def split(cells, parts):
    lanes = [[] for _ in range(parts)]
    load = [0.0] * parts
    for c in sorted(cells, key=cost, reverse=True):
        i = load.index(min(load))
        lanes[i].append(c)
        load[i] += cost(c)
    return lanes


def smoke_cells(n=2):
    return [cell("coco_long_form", "long_desc", 1024, n=n, repeats=1, suffix=".smoke"),
            cell("hrbench_8k", "native_qa", 4096, n=n, repeats=1, suffix=".smoke"),
            cell("mmlongbench", "long_summary", 4096, 8, n=n, repeats=1, suffix=".smoke"),
            cell("videomme", "long_desc", 4096, 32, n=n, repeats=1, suffix=".smoke")]


def batch_check_cells():
    # Same 4 coco requests at BS=4 (one batch) to compare against BS=1 smoke rows.
    return [cell("coco_long_form", "long_desc", 1024, n=4, repeats=1, batch_size=4, warmup="batch",
                 suffix=".bscheck")]


ORIGINAL_NATIVE = {
    # Unmodified upstream adapter families (batch-1, K=7) for the BS=1 parity check.
    A: "/llm-align/liuchonghan/VelaDraft-q3vlcont-eval/research/qwen3vl8b_cont_mmspec/native",
    B: "/llm-align/liuchonghan/runs/vch/repo/vendor/veladraft/research/qwen36_native_vllm",
}


def orig(stage, target, method, gpus, cells):
    import os
    root = os.environ.get("P2_ORIG_NATIVE_%s" % ("A" if target == A else "B"), ORIGINAL_NATIVE[target])
    cells = [dict(c, cell_id=c["cell_id"] + ".orig") for c in cells]
    return job(stage, target, method, gpus, cells, tag="_orig", native_root=root)


def stage0():
    s = "stage0"
    gate = [cell("coco_gate", "long_desc", 1280, n=24, repeats=2, pool="coco_gate", suffix=".gate")]
    sm = smoke_cells(4)
    parity = sm[:2]
    bs4 = batch_check_cells()
    return {
        "g0": {"gpus": [0], "jobs": [job(s, A, "ar", "0", sm), job(s, A, "dflash", "0", sm),
                                      orig(s, A, "dflash", "0", parity),
                                      job(s, A, "dflash", "0", bs4, tag="_bs4", max_num_seqs=4),
                                      job(s, A, "ar", "0", bs4, tag="_bs4", max_num_seqs=4),
                                      job(s, A, "ar", "0", gate, tag="_gate")]},
        "g1": {"gpus": [1], "jobs": [job(s, A, "dflash2", "1", sm), orig(s, A, "dflash2", "1", parity),
                                      job(s, A, "dspark", "1", sm), orig(s, A, "dspark", "1", parity),
                                      job(s, A, "dspark", "1", bs4, tag="_bs4", max_num_seqs=4),
                                      job(s, A, "dflash2", "1", bs4, tag="_bs4", max_num_seqs=4),
                                      job(s, A, "dflash", "1", gate, tag="_gate")]},
        "g23": {"gpus": [2, 3], "jobs": [job(s, B, "ar", "2,3", sm),
                                          job(s, B, "ar", "2,3", bs4, tag="_bs4", max_num_seqs=4)]},
        "g45": {"gpus": [4, 5], "jobs": [job(s, B, "dflash", "4,5", sm), orig(s, B, "dflash", "4,5", parity),
                                          job(s, B, "dflash", "4,5", bs4, tag="_bs4", max_num_seqs=4)]},
        "g67": {"gpus": [6, 7], "jobs": [job(s, B, "dflash2", "6,7", sm), orig(s, B, "dflash2", "6,7", parity),
                                          job(s, B, "dspark", "6,7", sm), orig(s, B, "dspark", "6,7", parity),
                                          job(s, B, "dspark", "6,7", bs4, tag="_bs4", max_num_seqs=4),
                                          job(s, B, "dflash2", "6,7", bs4, tag="_bs4", max_num_seqs=4)]},
    }


def stage1a():
    s, lanes = "stage1", {}
    halves = split(stage1_cells(), 2)
    for i, method in enumerate(settings.METHODS):
        for h in range(2):
            gpu = 2 * i + h
            lanes["g%d" % gpu] = {"gpus": [gpu], "jobs": [job(s, A, method, str(gpu), halves[h], tag="_p%d" % h)]}
    return lanes


def stage1b():
    s, lanes = "stage1", {}
    for i, method in enumerate(settings.METHODS):
        gpus = "%d,%d" % (2 * i, 2 * i + 1)
        lanes["g%d%d" % (2 * i, 2 * i + 1)] = {"gpus": [2 * i, 2 * i + 1],
                                                "jobs": [job(s, B, method, gpus, stage1_cells())]}
    return lanes


def bs_jobs(stage, target, method, gpus, slices, group):
    jobs = []
    for bs in settings.STAGE2["batch_sizes"]:
        n = max(settings.STAGE2["min_requests"], 2 * bs)
        cells = [cell(sl["task"], sl["prompt_mode"], sl["budget"], sl["frames"], n=n, repeats=2,
                      batch_size=bs, warmup="batch") for sl in slices]
        jobs.append(job(stage, target, method, gpus, cells, tag="_%s_bs%d" % (group, bs), max_num_seqs=bs,
                        bs_group="%s_%s_%s" % (target, method, group)))
    return jobs


def stage2a():
    s, lanes = "stage2", {}
    sl = settings.STAGE2["slices"]
    for i, method in enumerate(settings.METHODS):
        lanes["g%d" % (2 * i)] = {"gpus": [2 * i], "jobs": bs_jobs(s, A, method, str(2 * i), sl[:2], "cv")}
        lanes["g%d" % (2 * i + 1)] = {"gpus": [2 * i + 1],
                                      "jobs": bs_jobs(s, A, method, str(2 * i + 1), sl[2:], "doc")}
    return lanes


def stage2b():
    s, lanes = "stage2", {}
    for i, method in enumerate(settings.METHODS):
        gpus = "%d,%d" % (2 * i, 2 * i + 1)
        lanes["g%d%d" % (2 * i, 2 * i + 1)] = {"gpus": [2 * i, 2 * i + 1],
                                                "jobs": bs_jobs(s, B, method, gpus, settings.STAGE2["slices"], "all")}
    return lanes


def stage3_points(target):
    """High-pressure points picked from Stage 1/2 (P2_S3_POINTS json, per target).

    {"qwen3vl_8b": {"high_v": [task, mode, budget, frames], "high_bs": [task, mode, budget, frames, bs]}, ...}
    """
    import os
    points = json.loads(os.environ.get("P2_S3_POINTS") or "{}").get(target) or {}
    high_v = points.get("high_v") or ["mmlongbench", "long_summary", 16384, 16]
    high_bs = points.get("high_bs") or ["coco_long_form", "long_desc", 512, 1, 32]
    return high_v, high_bs


def point_cells(high_v, high_bs, n_v=32, suffix=""):
    t, m, b, f = high_v
    tb, mb, bb, fb, bs = high_bs
    v_cell = cell(t, m, b, f, n=n_v, repeats=2, suffix=".hv" + suffix)
    bs_cell = cell(tb, mb, bb, fb, n=max(settings.STAGE2["min_requests"], 2 * bs), repeats=2, batch_size=bs,
                   warmup="batch", suffix=".hbs" + suffix)
    return v_cell, bs_cell, bs


def diag_cells():
    picks = [("coco_long_form", "long_desc", 512, 1), ("coco_long_form", "long_desc", 2048, 1),
             ("coco_long_form", "long_desc", 8192, 1), ("hrbench_8k", "long_desc", 1024, 1),
             ("hrbench_8k", "long_desc", 4096, 1), ("hrbench_8k", "long_desc", 8192, 1),
             ("mmlongbench", "long_summary", 2048, 4), ("mmlongbench", "long_summary", 8192, 16),
             ("mmlongbench", "long_summary", 16384, 16), ("videomme", "long_desc", 2048, 16),
             ("videomme", "long_desc", 8192, 64), ("videomme", "long_desc", 16384, 64)]
    return [cell(t, m, b, f, n=8, repeats=1, suffix=".diag") for t, m, b, f in picks]


def sweep_jobs(stage, target, method, gpus, blocks, high_v, high_bs):
    jobs = []
    v_cell, bs_cell, bs = point_cells(high_v, high_bs)
    for block in blocks:
        k = block - 1
        tag = "_bsweep_b%d" % block
        jobs.append(job(stage, target, method, gpus, [dict(v_cell, cell_id=v_cell["cell_id"] + ".b%d" % block)],
                        tag=tag + "_hv", spec_k=k))
        jobs.append(job(stage, target, method, gpus, [dict(bs_cell, cell_id=bs_cell["cell_id"] + ".b%d" % block)],
                        tag=tag + "_hbs", spec_k=k, max_num_seqs=bs))
    return jobs


def ablation_jobs(stage, target, gpus, high_v, high_bs, thresholds=(None, 0.3, 0.5, 0.7)):
    jobs = []
    v_cell, bs_cell, bs = point_cells(high_v, high_bs, n_v=32, suffix=".conf")
    for t in thresholds:
        tag = "_conf_off" if t is None else "_conf_t%02d" % int(round(100 * t))
        for c, seqs, side in ((v_cell, 1, "hv"), (bs_cell, bs, "hbs")):
            jobs.append(job(stage, target, "dspark", gpus, [dict(c, cell_id=c["cell_id"] + tag)],
                            tag="%s_%s" % (tag, side), max_num_seqs=seqs, async_scheduling=False,
                            dspark_conf_threshold=t))
    # Matching AR under the same synchronous scheduling.
    for c, seqs, side in ((v_cell, 1, "hv"), (bs_cell, bs, "hbs")):
        jobs.append(job(stage, target, "ar", gpus, [dict(c, cell_id=c["cell_id"] + "_conf_off")],
                        tag="_conf_ar_%s" % side, max_num_seqs=seqs, async_scheduling=False))
    return jobs


def profile_jobs(stage, target, gpus, high_v, run_dir_hint="profile"):
    jobs = []
    t, m, b, f = high_v
    c = cell(t, m, b, f, n=2, repeats=1, suffix=".prof")
    for method in settings.METHODS:
        j = job(stage, target, method, gpus, [c], tag="_profile_hv")
        j["profile_dir"] = "__RUN__/profile/%s" % j["job_id"]
        j["profile_active"] = 5
        jobs.append(j)
    return jobs


def profile_bs_jobs(stage, target, gpus, high_bs):
    jobs = []
    t, m, b, f, bs = high_bs
    c = cell(t, m, b, f, n=bs, repeats=1, batch_size=bs, warmup="batch", suffix=".prof_bs")
    for method in settings.METHODS:
        j = job(stage, target, method, gpus, [c], tag="_profile_hbs", max_num_seqs=bs)
        j["profile_dir"] = "__RUN__/profile/%s" % j["job_id"]
        j["profile_delay"] = 48
        j["profile_active"] = 5
        jobs.append(j)
    return jobs


def diag_jobs(stage, target, gpus, methods):
    return [dict(job(stage, target, m, gpus, diag_cells(), tag="_diag"), diagnostic=True) for m in methods]


def stage3a():
    s = "stage3"
    hv, hbs = stage3_points(A)
    v_cell, bs_cell, bs = point_cells(hv, hbs)
    ar = [job(s, A, "ar", "4", [v_cell], tag="_ar_hv"), job(s, A, "ar", "4", [bs_cell], tag="_ar_hbs",
                                                             max_num_seqs=bs)]
    return {
        "g0": {"gpus": [0], "jobs": sweep_jobs(s, A, "dflash", "0", [2, 4], hv, hbs)},
        "g1": {"gpus": [1], "jobs": sweep_jobs(s, A, "dflash", "1", [8, 16], hv, hbs)},
        "g2": {"gpus": [2], "jobs": sweep_jobs(s, A, "dflash2", "2", [2, 4], hv, hbs)},
        "g3": {"gpus": [3], "jobs": sweep_jobs(s, A, "dflash2", "3", [8, 16], hv, hbs)},
        "g4": {"gpus": [4], "jobs": ar + diag_jobs(s, A, "4", ["ar"])},
        "g5": {"gpus": [5], "jobs": diag_jobs(s, A, "5", ["dflash", "dflash2"]) + profile_bs_jobs(s, A, "5", hbs)},
        "g6": {"gpus": [6], "jobs": diag_jobs(s, A, "6", ["dspark"]) + profile_jobs(s, A, "6", hv)},
        "g7": {"gpus": [7], "jobs": ablation_jobs(s, A, "7", hv, hbs)},
    }


def stage3b():
    s = "stage3"
    hv, hbs = stage3_points(B)
    v_cell, bs_cell, bs = point_cells(hv, hbs)
    ar = [job(s, B, "ar", "4,5", [v_cell], tag="_ar_hv"), job(s, B, "ar", "4,5", [bs_cell], tag="_ar_hbs",
                                                               max_num_seqs=bs)]
    return {
        "g01": {"gpus": [0, 1], "jobs": sweep_jobs(s, B, "dflash", "0,1", [2, 4, 8, 16], hv, hbs)},
        "g23": {"gpus": [2, 3], "jobs": sweep_jobs(s, B, "dflash2", "2,3", [2, 4, 8, 16], hv, hbs)},
        "g45": {"gpus": [4, 5], "jobs": ar + diag_jobs(s, B, "4,5", list(settings.METHODS)) + profile_bs_jobs(s, B, "4,5", hbs)},
        "g67": {"gpus": [6, 7], "jobs": ablation_jobs(s, B, "6,7", hv, hbs) + profile_jobs(s, B, "6,7", hv)},
    }


def debug():
    s = "debug"
    sm = [cell("coco_long_form", "long_desc", 1024, n=2, repeats=1, suffix=".smoke")]
    return {"g0": {"gpus": [0], "jobs": [job(s, A, "ar", "0", sm), job(s, A, "dspark", "0", sm),
                                          job(s, A, "dspark", "0", batch_check_cells(), tag="_bs4", max_num_seqs=4)]}}


STAGES = {"debug": debug, "stage0": stage0, "stage1a": stage1a, "stage1b": stage1b, "stage2a": stage2a,
          "stage2b": stage2b, "stage3a": stage3a, "stage3b": stage3b}


def write(stage: str, run_dir: Path, lanes: dict = None) -> list:
    lanes = lanes if lanes is not None else STAGES[stage]()
    (run_dir / "lanes").mkdir(parents=True, exist_ok=True)
    for lane_id, spec in lanes.items():
        for j in spec["jobs"]:
            if str(j.get("profile_dir", "")).startswith("__RUN__"):
                j["profile_dir"] = str(run_dir) + j["profile_dir"][len("__RUN__"):]
        (run_dir / "lanes" / ("%s.json" % lane_id)).write_text(json.dumps(dict(spec, lane=lane_id), indent=1))
    (run_dir / "plan.json").write_text(json.dumps({"stage": stage, "lanes": sorted(lanes)}, indent=1))
    return sorted(lanes)


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    print(" ".join(write(args[0], Path(args[1]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
