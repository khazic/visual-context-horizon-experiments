"""Run one GPU lane: a sequence of worker jobs, each in a fresh process.

    python -m phase2.lane <run_dir> <lane_id>

Jobs come from ``<run_dir>/lanes/<lane_id>.json``.  A job whose meta says
``done`` is skipped (resume).  BS-axis jobs carry ``bs_group``: after the first
OOM in a group the larger batch sizes are skipped and one bisection job at the
midpoint between the last good and the failing batch size is inserted.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from phase2 import settings

FAMILY = {"qwen3vl_8b": "qwen3vl8b", "qwen36_35b": "qwen36"}
BOOT = {"dflash": "bootstrap_dflash.py", "dflash2": "bootstrap_dflash2.py", "dspark": "bootstrap_heads.py"}


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def cpu_slice(gpus: list) -> list:
    cpus = sorted(os.sched_getaffinity(0))
    per = max(1, len(cpus) // 8)
    out = []
    for gpu in gpus:
        out += cpus[gpu * per:(gpu + 1) * per]
    return out or cpus


def job_env(job: dict) -> dict:
    env = dict(os.environ)
    repo = str(settings.REPO)
    env["PYTHONPATH"] = os.pathsep.join([str(settings.REPO / "phase2" / "bootstrap"), repo])
    env["CUDA_VISIBLE_DEVICES"] = job["gpus"]
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    threads = str(settings.PROTOCOL["omp_threads"])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = threads
    env["VCH2_SPEC_K"] = str(job.get("spec_k", settings.PROTOCOL["spec_tokens"]))
    scratch = settings.scratch_root()
    # Compile caches per lane AND per engine family: vLLM's compile-cache key does not
    # see the adapter's patched forward, so a DFlash2 draft graph would otherwise be
    # replayed for a DSpark/DFlash draft (stage 0 failure "Expected tensors only").
    lane = job["gpus"].replace(",", "_")
    family = "%s_%s_k%s%s" % (job["target"], job["method"], env["VCH2_SPEC_K"],
                              "_orig" if job.get("native_root") else "")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(scratch / "inductor" / ("lane" + lane) / family)
    env["TRITON_CACHE_DIR"] = str(scratch / "triton" / ("lane" + lane))
    env["VLLM_CACHE_ROOT"] = str(scratch / "vllm" / ("lane" + lane) / family)
    env.pop("VCH2_ADAPTER_BOOTSTRAP", None)
    if job["method"] != "ar":
        # native_root: run an unmodified upstream adapter family (BS=1 parity check).
        root = Path(job["native_root"]) if job.get("native_root") else \
            settings.REPO / "phase2" / "native" / FAMILY[job["target"]]
        env["VCH2_ADAPTER_BOOTSTRAP"] = str(root / BOOT[job["method"]])
        if job["target"] == "qwen36_35b":
            env["Q36_DRAFT_CUDAGRAPH"] = "PIECEWISE"
    if job.get("dspark_conf_threshold") is not None:
        env["VCH2_DSPARK_CONF_THRESHOLD"] = str(job["dspark_conf_threshold"])
    for key, value in (job.get("env") or {}).items():
        env[key] = str(value)
    return env


def job_status(run_dir: Path, job: dict) -> str:
    meta = run_dir / "meta" / ("%s.json" % job["job_id"])
    if not meta.is_file():
        return "todo"
    try:
        return json.loads(meta.read_text()).get("status", "todo")
    except ValueError:
        return "todo"


def had_oom(run_dir: Path, job: dict) -> bool:
    rows = run_dir / "rows" / ("%s.jsonl" % job["job_id"])
    if not rows.is_file():
        return False
    for line in rows.read_text().splitlines():
        if '"status": "oom"' in line:
            return True
    return False


def run_job(run_dir: Path, job: dict, log_dir: Path) -> int:
    job = dict(job, run_dir=str(run_dir))
    path = run_dir / "jobs" / ("%s.json" % job["job_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, indent=1))
    log = log_dir / ("%s.log" % job["job_id"])
    cores = cpu_slice([int(g) for g in job["gpus"].split(",")])
    command = ["taskset", "-c", ",".join(str(c) for c in cores), sys.executable, "-m", "phase2.worker", str(path)]
    with open(log, "a") as handle:
        handle.write("[lane] %s start %s gpus=%s cores=%d\n" % (stamp(), job["job_id"], job["gpus"], len(cores)))
        handle.flush()
        code = subprocess.run(command, cwd=str(settings.REPO), env=job_env(job), stdout=handle,
                              stderr=subprocess.STDOUT).returncode
        handle.write("[lane] %s end %s rc=%d\n" % (stamp(), job["job_id"], code))
    return code


def lane_has_pending(run_dir: Path, lane_id: str) -> bool:
    spec = json.loads((run_dir / "lanes" / ("%s.json" % lane_id)).read_text())
    return any(not (job_status(run_dir, j) == "done" and not had_oom(run_dir, j)) for j in spec["jobs"])


def pending_lanes(run_dir: Path) -> list:
    plan = json.loads((run_dir / "plan.json").read_text())
    return [lid for lid in plan.get("lanes", []) if lane_has_pending(run_dir, lid)]


def wait_gpus_free(gpu_strs: list, timeout: float = 30.0) -> None:
    """Wait briefly for worker teardown to release GPU memory before parking."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                 "-i", ",".join(gpu_strs)], text=True)
            if all(int(x.strip()) < 2000 for x in out.splitlines() if x.strip()):
                return
        except Exception:
            return
        time.sleep(1.5)


def release_lane_gpus(gpus: list) -> None:
    """Remove finished lane GPUs from no_floor_gpus and park them immediately."""
    gpu_strs = [str(g) for g in gpus]
    if not gpu_strs:
        return
    wait_gpus_free(gpu_strs)
    nofloor = os.environ.get("P2_NOFLOOR_FILE", "")
    park = os.environ.get("P2_PARK_GPUS", "")
    lock_path = (nofloor + ".lock") if nofloor else ""
    lock_handle = None
    try:
        if lock_path:
            Path(lock_path).parent.mkdir(parents=True, exist_ok=True)
            lock_handle = open(lock_path, "w")
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        if nofloor and Path(nofloor).is_file():
            keep = [line for line in Path(nofloor).read_text().splitlines()
                    if line.strip() and line.strip() not in gpu_strs]
            if keep:
                Path(nofloor).write_text("\n".join(keep) + "\n")
            else:
                Path(nofloor).unlink(missing_ok=True)
        if park and Path(park).is_file():
            subprocess.run(["bash", park, " ".join(gpu_strs)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, check=False)
    finally:
        if lock_handle is not None:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    if args and args[0] == "--pending":
        print(" ".join(pending_lanes(Path(args[1]))))
        return 0
    run_dir, lane_id = Path(args[0]), args[1]
    spec = json.loads((run_dir / "lanes" / ("%s.json" % lane_id)).read_text())
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs = list(spec["jobs"])
    groups = {}
    results = []
    index = 0
    try:
        while index < len(jobs):
            job = jobs[index]
            index += 1
            group = job.get("bs_group")
            state = groups.setdefault(group, {"ok": None, "oom": None, "bisected": False}) if group else None
            if state and state["oom"] is not None and int(job["max_num_seqs"]) >= state["oom"] and not job.get("bisect"):
                results.append({"job_id": job["job_id"], "status": "skipped_after_oom"})
                continue
            if job_status(run_dir, job) == "done" and not had_oom(run_dir, job):
                code = 0
            else:
                code = run_job(run_dir, job, log_dir)
            oom = code == 3 or had_oom(run_dir, job) or (
                state is not None and state["ok"] is not None and code in (2, 4))
            results.append({"job_id": job["job_id"], "rc": code, "oom": oom, "finished": stamp()})
            if state is not None:
                bs = int(job["max_num_seqs"])
                if oom:
                    state["oom"] = bs if state["oom"] is None else min(state["oom"], bs)
                    if not state["bisected"] and state["ok"] and bs - state["ok"] > 8:
                        mid = (state["ok"] + bs) // 2
                        mid -= mid % 8
                        if state["ok"] < mid < bs:
                            extra = json.loads(json.dumps(job))
                            extra["job_id"] = job["job_id"].rsplit("_bs", 1)[0] + "_bs%d" % mid
                            extra["max_num_seqs"] = mid
                            extra["bisect"] = True
                            for cell in extra["cells"]:
                                cell["batch_size"] = mid
                                cell["n"] = max(settings.STAGE2["min_requests"], 2 * mid)
                                cell["cell_id"] = cell["cell_id"].rsplit("_bs", 1)[0] + "_bs%d" % mid
                            jobs.insert(index, extra)
                            state["bisected"] = True
                else:
                    state["ok"] = max(state["ok"] or 0, bs)
            (run_dir / "lanes" / ("%s.result.json" % lane_id)).write_text(
                json.dumps({"lane": lane_id, "results": results, "updated": stamp()}, indent=1))
    finally:
        release_lane_gpus(spec.get("gpus") or [])
    print("LANE_DONE %s %s" % (lane_id, stamp()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
