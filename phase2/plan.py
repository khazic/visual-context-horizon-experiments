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


def stage0():
    s = "stage0"
    gate = [cell("coco_gate", "long_desc", 1280, n=24, repeats=2, pool="coco_gate", suffix=".gate")]
    sm = smoke_cells(4)
    return {
        "g0": {"gpus": [0], "jobs": [job(s, A, "ar", "0", sm), job(s, A, "dflash", "0", sm),
                                      job(s, A, "dflash", "0", batch_check_cells(), tag="_bs4", max_num_seqs=4),
                                      job(s, A, "ar", "0", gate, tag="_gate")]},
        "g1": {"gpus": [1], "jobs": [job(s, A, "dflash2", "1", sm), job(s, A, "dspark", "1", sm),
                                      job(s, A, "dspark", "1", batch_check_cells(), tag="_bs4", max_num_seqs=4),
                                      job(s, A, "dflash2", "1", batch_check_cells(), tag="_bs4", max_num_seqs=4),
                                      job(s, A, "dflash", "1", gate, tag="_gate")]},
        "g23": {"gpus": [2, 3], "jobs": [job(s, B, "ar", "2,3", sm),
                                          job(s, B, "ar", "2,3", batch_check_cells(), tag="_bs4", max_num_seqs=4)]},
        "g45": {"gpus": [4, 5], "jobs": [job(s, B, "dflash", "4,5", sm),
                                          job(s, B, "dflash", "4,5", batch_check_cells(), tag="_bs4", max_num_seqs=4)]},
        "g67": {"gpus": [6, 7], "jobs": [job(s, B, "dflash2", "6,7", sm), job(s, B, "dspark", "6,7", sm),
                                          job(s, B, "dspark", "6,7", batch_check_cells(), tag="_bs4", max_num_seqs=4),
                                          job(s, B, "dflash2", "6,7", batch_check_cells(), tag="_bs4", max_num_seqs=4)]},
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


def debug():
    s = "debug"
    sm = [cell("coco_long_form", "long_desc", 1024, n=2, repeats=1, suffix=".smoke")]
    return {"g0": {"gpus": [0], "jobs": [job(s, A, "ar", "0", sm), job(s, A, "dspark", "0", sm),
                                          job(s, A, "dspark", "0", batch_check_cells(), tag="_bs4", max_num_seqs=4)]}}


STAGES = {"debug": debug, "stage0": stage0, "stage1a": stage1a, "stage1b": stage1b, "stage2a": stage2a,
          "stage2b": stage2b}


def write(stage: str, run_dir: Path, lanes: dict = None) -> list:
    lanes = lanes if lanes is not None else STAGES[stage]()
    (run_dir / "lanes").mkdir(parents=True, exist_ok=True)
    for lane_id, spec in lanes.items():
        (run_dir / "lanes" / ("%s.json" % lane_id)).write_text(json.dumps(dict(spec, lane=lane_id), indent=1))
    (run_dir / "plan.json").write_text(json.dumps({"stage": stage, "lanes": sorted(lanes)}, indent=1))
    return sorted(lanes)


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    print(" ".join(write(args[0], Path(args[1]))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
