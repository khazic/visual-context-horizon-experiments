"""vLLM worker extension used through ``LLM.collective_rpc`` (runs inside each worker)."""
from __future__ import annotations


class Phase2Worker:
    """Mixed into the vLLM GPU worker via ``worker_extension_cls``."""

    _vch2_timers = None

    def vch2_info(self) -> dict:
        import torch
        runner = self.model_runner
        info = {
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "device": torch.cuda.get_device_name(),
        }
        config = getattr(runner, "kv_cache_config", None)
        if config is not None:
            info["kv_pool_blocks"] = int(getattr(config, "num_blocks", 0) or 0)
            groups = getattr(config, "kv_cache_groups", None) or []
            sizes = []
            for group in groups:
                spec = getattr(group, "kv_cache_spec", None)
                sizes.append(getattr(spec, "block_size", None))
            info["kv_block_tokens"] = sizes
        cache = getattr(getattr(runner, "cache_config", None), "num_gpu_blocks", None)
        if cache:
            info["num_gpu_blocks"] = int(cache)
        stats = getattr(runner, "_vch2_conf_stats", None)
        if stats:
            info["dspark_conf_stats"] = dict(stats)
        return info

    def vch2_reset_peak(self) -> bool:
        import torch
        torch.cuda.reset_peak_memory_stats()
        return True

    def vch2_timers(self, action: str):
        """attach | read (and reset) | detach CUDA-event stage timers."""
        import torch
        if action == "attach":
            if self._vch2_timers is None:
                self._vch2_timers = StageTimers(self.model_runner, torch)
                self._vch2_timers.attach()
            return True
        if self._vch2_timers is None:
            return {}
        if action == "read":
            torch.cuda.synchronize()
            out = self._vch2_timers.read()
            self._vch2_timers.events.clear()
            return out
        self._vch2_timers.detach()
        self._vch2_timers = None
        return True


class StageTimers:
    """Request-scoped CUDA events around the runner stages (diagnostic jobs only)."""

    METHODS = {
        "_execute_mm_encoder": "vision_encoder",
        "_model_forward": "target_forward",
        "_sample": "sampler",
        "propose_draft_token_ids": "draft_proposer",
        "_preprocess": "runner_preprocess_inclusive",
    }

    def __init__(self, runner, torch):
        self.runner = runner
        self.torch = torch
        self.events = {}
        self.original = []

    def attach(self):
        for name, label in self.METHODS.items():
            if hasattr(self.runner, name):
                self._attach(self.runner, name, label)
        if hasattr(self.runner.model, "compute_logits"):
            self._attach(self.runner.model, "compute_logits", "target_lm_head")
        drafter = getattr(self.runner, "drafter", None)
        if drafter is not None and getattr(drafter, "model", None) is not None:
            model = drafter.model
            if hasattr(model, "precompute_and_store_context_kv"):
                self._attach(model, "precompute_and_store_context_kv", "draft_context_kv")
            self._attach(model, "forward", "draft_forward")
            if hasattr(drafter, "_sample_draft_tokens"):
                self._attach(drafter, "_sample_draft_tokens", "draft_sample_or_selector")

    def _attach(self, item, name, label):
        original = getattr(item, name)
        self.original.append((item, name, original))
        setattr(item, name, self._timed(original, label))

    def _timed(self, method, label):
        torch = self.torch

        def wrapper(*args, **kwargs):
            first = torch.cuda.Event(enable_timing=True)
            last = torch.cuda.Event(enable_timing=True)
            first.record()
            result = method(*args, **kwargs)
            last.record()
            self.events.setdefault(label, []).append((first, last))
            return result
        return wrapper

    def detach(self):
        for item, name, method in reversed(self.original):
            setattr(item, name, method)
        self.original.clear()

    def read(self) -> dict:
        return {label: [start.elapsed_time(end) for start, end in events]
                for label, events in self.events.items()}
