"""Run one engine configuration (one fresh process): AR or SD for one target,
method, K and max_num_seqs, over a list of cells.

    python -m phase2.worker <job.json>

Every request row is appended to ``<run_dir>/rows/<job_id>.jsonl`` and the file
is flushed and fsynced after every cell; an OOM or length cap inside a cell is
written as rows with ``oom_or_cap_flag=true`` and the job moves on.  Images are
decoded and resized to the cell budget before the timer starts (renderer fix):
inside the timed window only vLLM's own processor/renderer, the vision encoder,
prefill and decode run.
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

from phase2 import settings

BOOTSTRAPS = {"dflash": "bootstrap_dflash.py", "dflash2": "bootstrap_dflash2.py",
              "dspark": "bootstrap_heads.py"}


def stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def is_oom(error: BaseException) -> bool:
    text = ("%s %r" % (error, error)).lower()
    return ("out of memory" in text or "outofmemory" in text or "cuda error: out of memory" in text
            or "no available memory" in text or "not enough memory" in text
            or "to serve at least one request" in text)


def is_cap(error: BaseException) -> bool:
    text = str(error).lower()
    return ("max_model_len" in text or "maximum model length" in text or "too long" in text
            or "exceeds" in text and "length" in text)


# --------------------------------------------------------------------------- inputs

def resize_to_tokens(image, tokens: int, unit: int):
    """Resize (up or down) so the image supplies ~tokens visual tokens, sides multiple of unit.

    Done before the timer, so vLLM's processor sees an already-aligned image and
    its smart_resize is the identity.
    """
    from PIL import Image
    width, height = image.size
    scale = math.sqrt(float(tokens) * unit * unit / float(width * height))
    w = max(1, int(round(width * scale / unit)))
    h = max(1, int(round(height * scale / unit)))
    while w * h > tokens and (w > 1 or h > 1):
        if w >= h:
            w -= 1
        else:
            h -= 1
    w, h = max(2, w), max(2, h)
    size = (w * unit, h * unit)
    if size == image.size:
        return image.copy()
    return image.resize(size, Image.BICUBIC)


def frame_indices(available: int, frames: int) -> list:
    if frames >= available:
        return list(range(available))
    return [int(i * available / frames) for i in range(frames)]


def prompt_text(sample: dict, task: str, mode: str) -> str:
    if mode in ("native_qa", "native_mcq"):
        return sample["question"]
    if task == "mmlongbench":
        return settings.DOC_SUMMARY_PROMPT
    if task == "videomme":
        return settings.VIDEO_DESCRIPTION_PROMPT
    if task.startswith("coco"):
        return PHASE1_LONG_FORM_PROMPT
    return settings.LONG_DESCRIPTION_PROMPT


# Phase-1 long_form prompt (research/visual_context_horizon/configs/dflash.json).
PHASE1_LONG_FORM_PROMPT = (
    "Describe this image in detail. Describe the scene, the visible objects and people, "
    "their attributes, actions, spatial relationships, and the background. Ground your "
    "description in visible evidence and avoid speculation.")


def build_request(sample: dict, cell: dict, processor, unit: int) -> dict:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    records = sample["images"]
    frames = int(cell.get("frames") or 1)
    picked = [records[i] for i in frame_indices(len(records), frames)]
    per_image = max(1, int(cell["budget"]) // len(picked))
    images = []
    for record in picked:
        with Image.open(record["path"]) as handle:
            images.append(resize_to_tokens(handle.convert("RGB"), per_image, unit))
    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": prompt_text(sample, cell["task"], cell["prompt_mode"])})
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
        **settings.PROTOCOL["chat_template_kwargs"])
    return {"prompt": prompt, "multi_modal_data": {"image": images}}


# --------------------------------------------------------------------------- engine

def engine_kwargs(job: dict) -> dict:
    target = settings.TARGETS[job["target"]]
    proto = settings.PROTOCOL
    batch = int(job["max_num_seqs"])
    k = int(job.get("spec_k", proto["spec_tokens"]))
    kwargs = dict(
        model=settings.target_path(job["target"]), dtype="bfloat16",
        tensor_parallel_size=int(target["tp"]), max_model_len=proto["max_model_len"],
        max_num_seqs=batch, max_num_batched_tokens=int(job.get("max_num_batched_tokens", 16384)),
        gpu_memory_utilization=float(job.get("gpu_memory_utilization", proto["gpu_memory_utilization"])),
        enable_prefix_caching=proto["enable_prefix_caching"],
        mm_processor_cache_gb=proto["mm_processor_cache_gb"],
        limit_mm_per_prompt={"image": 64},
        mm_processor_kwargs={"min_pixels": 4 * 1024, "max_pixels": 17 * 1024 * 1024},
        enforce_eager=False, generation_config="vllm", seed=proto["seed"],
        disable_log_stats=False,
        worker_extension_cls="phase2.worker_ext.Phase2Worker",
    )
    if "async_scheduling" in job:
        kwargs["async_scheduling"] = bool(job["async_scheduling"])
    if job.get("profile_dir"):
        kwargs["profiler_config"] = dict(
            profiler="torch", torch_profiler_dir=job["profile_dir"],
            torch_profiler_with_stack=False, torch_profiler_record_shapes=False,
            torch_profiler_with_memory=False, torch_profiler_dump_cuda_time_total=False,
            ignore_frontend=True, delay_iterations=int(job.get("profile_delay", 24)),
            warmup_iterations=0, active_iterations=int(job.get("profile_active", 5)))
    if job["method"] == "ar":
        graph = target["ar_cudagraph_mode"]
        if graph != "FULL_AND_PIECEWISE":
            kwargs["compilation_config"] = {"cudagraph_mode": graph}
        return kwargs
    sizes = sorted({(k + 1) * b for b in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128) if b <= batch})
    kwargs.update(
        block_size=16, attention_config={"backend": "FLASH_ATTN"},
        compilation_config=dict(mode=3, cudagraph_mode=job.get("sd_graph", target["sd_cudagraph_mode"]),
                                cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=max(sizes)),
        speculative_config=dict(model=job["draft"], method="dflash", num_speculative_tokens=k,
                                draft_tensor_parallel_size=int(target["tp"]),
                                attention_backend="FLASH_ATTN"))
    if job["method"] in ("dspark", "dflash2"):
        kwargs["speculative_config"]["use_local_argmax_reduction"] = False
    return kwargs


class Capture:
    """Client-side engine output observer (timestamps, spec counters, KV usage)."""

    def __init__(self, llm):
        self.llm = llm
        self.core = llm.llm_engine.engine_core
        self.original = self.core.get_output
        self.renderer = getattr(llm, "renderer", None)
        self.original_render = getattr(self.renderer, "render_cmpl", None)
        self.reset()

    def reset(self):
        self.first, self.last, self.tokens = {}, {}, {}
        self.steps = 0
        self.drafts = self.draft_tokens = self.accepted = 0
        self.accepted_per_pos = None
        self.kv_usage = []
        self.preemptions = 0
        self.render_ns = 0

    def __enter__(self):
        capture = self

        def get():
            output = capture.original()
            now = time.perf_counter_ns()
            for event in output.outputs or ():
                rid = event.request_id
                if event.new_token_ids:
                    capture.first.setdefault(rid, now)
                    capture.last[rid] = now
                    capture.tokens[rid] = capture.tokens.get(rid, 0) + len(event.new_token_ids)
                for item in getattr(event, "events", None) or ():
                    if "PREEMPT" in str(getattr(item, "type", "")).upper():
                        capture.preemptions += 1
            stats = output.scheduler_stats
            if stats is not None:
                capture.steps += 1
                capture.kv_usage.append(float(stats.kv_cache_usage))
                spec = stats.spec_decoding_stats
                if spec is not None:
                    capture.drafts += int(spec.num_drafts)
                    capture.draft_tokens += int(spec.num_draft_tokens)
                    capture.accepted += int(spec.num_accepted_tokens)
                    per_pos = list(spec.num_accepted_tokens_per_pos)
                    if capture.accepted_per_pos is None:
                        capture.accepted_per_pos = per_pos
                    else:
                        capture.accepted_per_pos = [a + b for a, b in zip(capture.accepted_per_pos, per_pos)]
            return output

        def render(*args, **kwargs):
            started = time.perf_counter_ns()
            try:
                return capture.original_render(*args, **kwargs)
            finally:
                capture.render_ns += time.perf_counter_ns() - started

        self.core.get_output = get
        if self.original_render is not None:
            self.renderer.render_cmpl = render
        return self

    def __exit__(self, *exc):
        self.core.get_output = self.original
        if self.original_render is not None:
            self.renderer.render_cmpl = self.original_render


def image_token_id(processor, target: str):
    value = settings.TARGETS[target].get("image_token_id")
    if value is not None:
        return value
    value = getattr(processor, "image_token_id", None)
    if value is None:
        value = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return int(value)


# --------------------------------------------------------------------------- run

def _tag_hashes(obj, tag: str):
    if isinstance(obj, str):
        return obj + tag
    if isinstance(obj, list):
        return [_tag_hashes(x, tag) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_tag_hashes(x, tag) for x in obj)
    if isinstance(obj, dict):
        return {k: _tag_hashes(v, tag) for k, v in obj.items()}
    return obj


def prerender_requests(llm, pool, requests):
    """Pre-render unique samples once outside the timed window (renderer fix).

    vLLM's Qwen2VL/Qwen3VL image processor runs on CPU inside render_cmpl; moving
    it outside the timed loop eliminates host-CPU jitter between AR and SD.  Each
    physical request still gets a fresh mm_hashes tag so encoder_cache never
    reuses vision embeddings across repeats or batched copies.
    """
    cache = {}
    out = []
    for sample, req in zip(pool, requests):
        base_id = str(sample["id"]).split("#")[0]
        if base_id not in cache:
            cache[base_id] = llm._preprocess_cmpl([req])[0]
        out.append(cache[base_id])
    return out


def fresh_inputs(rendered, counter):
    out = []
    for item in rendered:
        copy = dict(item)
        if copy.get("mm_hashes"):
            counter[0] += 1
            copy["mm_hashes"] = _tag_hashes(copy["mm_hashes"], ":%d" % counter[0])
        out.append(copy)
    return out


def run_batch(llm, params, rendered_batch, capture, counter):
    from vllm.outputs import RequestOutput
    inputs = fresh_inputs(rendered_batch, counter)
    capture.reset()
    started = time.perf_counter_ns()
    with capture:
        t_add = time.perf_counter_ns()
        llm._render_and_add_requests(inputs, [params] * len(inputs))
        capture.render_ns += time.perf_counter_ns() - t_add
        outputs = llm._run_engine(RequestOutput, use_tqdm=False)
    ended = time.perf_counter_ns()
    return outputs, started, ended


def capture_key(capture, rid: str, single: bool):
    """Engine-core request ids carry a suffix; map the client id onto them."""
    if rid in capture.first:
        return rid
    for key in capture.first:
        if key.startswith(rid + "-") or key.startswith(rid + "_") or key.endswith("-" + rid):
            return key
    if single and len(capture.first) == 1:
        return next(iter(capture.first))
    return rid


def rows_for(job, cell, samples, outputs, started, ended, capture, repeat, image_token, timers=None):
    rows = []
    batch_ms = (ended - started) / 1e6
    for sample, output in zip(samples, outputs):
        generated = output.outputs[0]
        rid = output.request_id
        key = capture_key(capture, rid, len(samples) == 1)
        n_out = len(generated.token_ids)
        first, last = capture.first.get(key), capture.last.get(key)
        ttft_ms = (first - started) / 1e6 if first else None
        decode_ms = (last - first) / 1e6 if first and last else None
        prompt_ids = output.prompt_token_ids or []
        visual = sum(1 for t in prompt_ids if t == image_token)
        row = {
            "status": "complete", "job_id": job["job_id"], "stage": job["stage"],
            "cell_id": cell["cell_id"], "target": job["target"],
            "target_family": settings.TARGETS[job["target"]]["family"],
            "target_model": settings.TARGETS[job["target"]]["repo"],
            "tp_size": settings.TARGETS[job["target"]]["tp"],
            "method": job["method"], "arm": "ar" if job["method"] == "ar" else "sd",
            "drafter_repo": job.get("drafter_repo"), "drafter_rev": job.get("drafter_rev"),
            "dataset_regime": cell["task"], "prompt_mode": cell["prompt_mode"],
            "budget": cell["budget"],
            "n_images_or_frames": len(frame_indices(len(sample["images"]), int(cell.get("frames") or 1))),
            "frames": cell.get("frames", 1), "block_size": int(job.get("spec_k", 7)) + 1,
            "batch_size": cell.get("batch_size", 1), "max_num_seqs": job["max_num_seqs"],
            "repeat": repeat, "sample_id": sample["id"], "request_id": rid,
            "prompt_tokens": len(prompt_ids), "visual_tokens": visual,
            "output_tokens": n_out, "finish_reason": generated.finish_reason,
            "e2e_ms": batch_ms if len(samples) == 1 else ((last - started) / 1e6 if last else None),
            "batch_wall_ms": batch_ms, "ttft_ms": ttft_ms, "decode_ms": decode_ms,
            "tpot_ms": (decode_ms / (n_out - 1)) if decode_ms and n_out > 1 else None,
            "renderer_ms": capture.render_ns / 1e6 / max(1, len(samples)),
            "dspark_conf_threshold": job.get("dspark_conf_threshold"),
            "token_ids": list(generated.token_ids), "text": generated.text,
            "timestamp": stamp(), "gpus": job["gpus"],
        }
        if len(samples) == 1:
            row.update(
                draft_rounds=capture.drafts, proposed_draft_tokens=capture.draft_tokens,
                accepted_draft_tokens=capture.accepted, accepted_per_pos=capture.accepted_per_pos,
                engine_steps=capture.steps, kv_preemption_count=capture.preemptions,
                max_scheduler_kv_usage_fraction=max(capture.kv_usage, default=None))
            if timers is not None:
                row["stage_timers_ms"] = timers
        rows.append(row)
    if len(samples) > 1:
        summary = {
            "draft_rounds": capture.drafts, "proposed_draft_tokens": capture.draft_tokens,
            "accepted_draft_tokens": capture.accepted, "accepted_per_pos": capture.accepted_per_pos,
            "engine_steps": capture.steps, "kv_preemption_count": capture.preemptions,
            "max_scheduler_kv_usage_fraction": max(capture.kv_usage, default=None),
            "mean_scheduler_kv_usage_fraction": (sum(capture.kv_usage) / len(capture.kv_usage)
                                                 if capture.kv_usage else None),
            "renderer_ms_total": capture.render_ns / 1e6,
        }
        for row in rows:
            row["batch_summary"] = summary
    return rows


def error_rows(job, cell, samples, repeat, error, flag):
    return [{"status": "oom" if is_oom(error) else ("cap" if flag else "failed"),
             "oom_or_cap_flag": bool(flag), "job_id": job["job_id"], "stage": job["stage"],
             "cell_id": cell["cell_id"], "target": job["target"],
             "target_family": settings.TARGETS[job["target"]]["family"],
             "tp_size": settings.TARGETS[job["target"]]["tp"], "method": job["method"],
             "dataset_regime": cell["task"], "prompt_mode": cell["prompt_mode"],
             "budget": cell["budget"], "frames": cell.get("frames", 1),
             "block_size": int(job.get("spec_k", 7)) + 1, "batch_size": cell.get("batch_size", 1),
             "repeat": repeat, "sample_id": sample["id"],
             "error": ("%s: %s" % (type(error).__name__, error))[:800], "timestamp": stamp()}
            for sample in samples]


def main(argv=None) -> int:
    job_path = Path((argv or sys.argv[1:])[0])
    job = json.loads(job_path.read_text())
    run_dir = Path(job["run_dir"])
    rows_path = run_dir / "rows" / ("%s.jsonl" % job["job_id"])
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir / "meta" / ("%s.json" % job["job_id"])
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((settings.runs_root() / "manifest.json").read_text())
    done = set()
    if rows_path.is_file():
        for line in rows_path.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("status") == "complete" or row.get("oom_or_cap_flag"):
                done.add((row["cell_id"], row["repeat"]))

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    target = settings.TARGETS[job["target"]]
    processor = AutoProcessor.from_pretrained(settings.target_path(job["target"]), local_files_only=True)
    unit = target["patch"] * target["merge"]
    image_token = image_token_id(processor, job["target"])
    params = SamplingParams(temperature=0.0, max_tokens=settings.PROTOCOL["max_new_tokens"],
                            seed=settings.PROTOCOL["seed"], ignore_eos=False,
                            stop_token_ids=list(target["stop_token_ids"]))
    meta = {"job": job, "started": stamp(), "engine_kwargs": None, "status": "starting"}
    kwargs = engine_kwargs(job)
    # Snapshot now: vLLM mutates nested config dicts (adds ModelConfig objects).
    meta["engine_kwargs"] = json.loads(json.dumps(kwargs, default=str))
    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    t0 = time.time()
    try:
        llm = LLM(**kwargs)
    except Exception as error:
        traceback.print_exc()
        flag = is_oom(error) or is_cap(error)
        with open(rows_path, "a") as handle:
            for cell in job["cells"]:
                pool = [s for s in cell_samples(manifest, cell)]
                for row in error_rows(job, cell, pool[:1], -1, error, flag):
                    row["engine_start_failed"] = True
                    handle.write(json.dumps(row) + "\n")
        meta.update(status="engine_failed", error=str(error)[:2000], oom=is_oom(error))
        meta_path.write_text(json.dumps(meta, indent=1, default=str))
        return 3 if is_oom(error) else 2
    meta["startup_seconds"] = round(time.time() - t0, 1)
    try:
        meta["worker_info"] = llm.collective_rpc("vch2_info")
    except Exception as error:
        meta["worker_info"] = {"error": str(error)[:300]}
    meta["status"] = "running"
    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    capture = Capture(llm)
    mm_counter = [0]
    diagnostic = bool(job.get("diagnostic"))
    if diagnostic:
        llm.collective_rpc("vch2_timers", args=("attach",))
    engine_dead = False
    for cell in job["cells"]:
        if engine_dead:
            break
        pool = cell_samples(manifest, cell)
        repeats = int(cell.get("repeats", settings.PROTOCOL["repeats"]))
        if all((cell["cell_id"], r) in done for r in range(repeats)):
            continue
        batch = int(cell.get("batch_size", 1))
        try:
            unique_req = {}
            requests = []
            for sample in pool:
                base_id = str(sample["id"]).split("#")[0]
                if base_id not in unique_req:
                    unique_req[base_id] = build_request(sample, cell, processor, unit)
                requests.append(unique_req[base_id])
            rendered = prerender_requests(llm, pool, requests)
            del requests, unique_req
        except Exception as error:
            with open(rows_path, "a") as handle:
                for row in error_rows(job, cell, pool, -1, error, False):
                    handle.write(json.dumps(row) + "\n")
            continue
        try:
            llm.collective_rpc("vch2_reset_peak")
            # Untimed warmup: one pass over the cell (BS=1) or one full batch (BS>1).
            warm_req = rendered if batch == 1 else rendered[:batch]
            if batch == 1 and cell.get("warmup", "full") == "full":
                for item in warm_req:
                    run_batch(llm, params, [item], capture, mm_counter)
            elif cell.get("warmup", "full") != "none":
                run_batch(llm, params, warm_req, capture, mm_counter)
            if diagnostic:
                llm.collective_rpc("vch2_timers", args=("read",))
            if job.get("profile_dir"):
                run_profile(llm, params, rendered, cell, capture, mm_counter)
            for repeat in range(repeats):
                if (cell["cell_id"], repeat) in done:
                    continue
                cell_rows = []
                if batch == 1:
                    for sample, item in zip(pool, rendered):
                        outputs, started, ended = run_batch(llm, params, [item], capture, mm_counter)
                        timers = None
                        if diagnostic:
                            timers = llm.collective_rpc("vch2_timers", args=("read",))[0]
                        cell_rows += rows_for(job, cell, [sample], outputs, started, ended, capture,
                                              repeat, image_token, timers)
                else:
                    outputs, started, ended = run_batch(llm, params, rendered, capture, mm_counter)
                    cell_rows += rows_for(job, cell, pool, outputs, started, ended, capture, repeat,
                                          image_token)
                info = llm.collective_rpc("vch2_info")
                for row in cell_rows:
                    row["worker_peak_reserved_bytes"] = max(i.get("peak_reserved_bytes", 0) for i in info)
                    row["target_kv_pool_blocks"] = info[0].get("kv_pool_blocks")
                    row["dspark_conf_stats_cumulative"] = info[0].get("dspark_conf_stats")
                    # Reaching max_new_tokens is the protocol, not a cap event.
                    row["oom_or_cap_flag"] = False
                with open(rows_path, "a") as handle:
                    for row in cell_rows:
                        handle.write(json.dumps(row) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                print("[cell] %s %s r%d n=%d %s" % (job["job_id"], cell["cell_id"], repeat,
                                                     len(cell_rows), stamp()), flush=True)
        except Exception as error:
            traceback.print_exc()
            flag = is_oom(error) or is_cap(error)
            with open(rows_path, "a") as handle:
                for row in error_rows(job, cell, pool, -1, error, flag):
                    handle.write(json.dumps(row) + "\n")
            gc.collect()
            text = str(error)
            if "EngineDead" in type(error).__name__ or "EngineCore" in text or "died" in text:
                engine_dead = True
        finally:
            del rendered
            gc.collect()
    meta["status"] = "engine_dead" if engine_dead else "done"
    meta["finished"] = stamp()
    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    return 4 if engine_dead else 0


def cell_samples(manifest: dict, cell: dict) -> list:
    key = cell.get("pool") or cell["task"]
    samples = list(manifest["samples"][key])
    n = int(cell.get("n", len(samples)))
    if n <= len(samples):
        return samples[:n]
    # BS axis: cycle the 32-sample pool to the requested request count (prefix and
    # multimodal caches are off, so a repeated sample is a fresh request).
    out = [dict(s, id="%s#%d" % (s["id"], i // len(samples))) for i, s in
           ((i, samples[i % len(samples)]) for i in range(n))]
    return out


def run_profile(llm, params, rendered, cell, capture, counter):
    """Torch profiler over a few steady decode steps of one request (Stage 3)."""
    llm.start_profile()
    try:
        run_batch(llm, params, rendered[:max(1, int(cell.get("batch_size", 1)))], capture, counter)
    finally:
        llm.stop_profile()


if __name__ == "__main__":
    sys.exit(main())
