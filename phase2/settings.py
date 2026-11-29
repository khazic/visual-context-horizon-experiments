"""Phase-2 settings: targets, drafters, datasets, locked protocol and stage grids.

Site paths come from the environment (a site env file kept outside the repo):
  P2_ASSETS   downloaded checkpoints and datasets (large files)
  P2_SCRATCH  node-local scratch for many small files (rendered pages, frames)
  P2_RUNS     run directories (per-cell JSONL rows, logs)
  TARGET_8B / TARGET_36B   local target snapshots
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _path(name: str, default: str) -> Path:
    return Path(os.environ.get(name) or default)


def assets_root() -> Path:
    return _path("P2_ASSETS", str(REPO / "assets" / "phase2"))


def scratch_root() -> Path:
    return _path("P2_SCRATCH", "/dev/shm/vch_phase2")


def runs_root() -> Path:
    return _path("P2_RUNS", str(REPO / "artifacts" / "phase2"))


def results_root() -> Path:
    return REPO / "results" / "phase2"


TARGETS = {
    "qwen3vl_8b": {
        "family": "dense_8b",
        "repo": "Qwen/Qwen3-VL-8B-Instruct",
        "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "path_env": "TARGET_8B",
        "tp": 1,
        "stop_token_ids": [151645, 151643],
        "image_token_id": 151655,
        "native": "qwen3vl8b",
        # Phase-1 protocol: SD PIECEWISE graphs; AR keeps vLLM's native defaults
        # (FULL_AND_PIECEWISE, automatic attention backend).
        "sd_cudagraph_mode": "PIECEWISE",
        "ar_cudagraph_mode": "FULL_AND_PIECEWISE",
        "patch": 16, "merge": 2,
    },
    "qwen36_35b": {
        "family": "hybrid_moe_35b",
        "repo": "Qwen/Qwen3.6-35B-A3B",
        "revision": "995ad96eacd98c81ed38be0c5b274b04031597b0",
        "path_env": "TARGET_36B",
        "tp": 2,
        "stop_token_ids": [248046, 248044],
        "image_token_id": None,  # resolved from the processor at run time
        "native": "qwen36",
        # Hybrid GDN + MoE: PIECEWISE replay dominates a step (153 -> 48 tok/s AR),
        # so both arms use the engine-native FULL_AND_PIECEWISE target graphs and
        # the draft keeps PIECEWISE (VelaDraft qwen36 FROZEN_CONFIG deviation).
        "sd_cudagraph_mode": "FULL_AND_PIECEWISE",
        "ar_cudagraph_mode": "FULL_AND_PIECEWISE",
        "patch": 16, "merge": 2,
    },
}


def target_path(target: str) -> str:
    entry = TARGETS[target]
    value = os.environ.get(entry["path_env"])
    if not value:
        raise RuntimeError("set %s to the local %s snapshot" % (entry["path_env"], entry["repo"]))
    return value


DRAFTERS = {
    "qwen3vl_8b": {
        "dflash": {"repo": "khazic/veladraft-qwen3vl8b-200k-dflash",
                   "revision": "37a5eb63b12d851fe6114f3aeb87dbc7174dec3d"},
        "dflash2": {"repo": "khazic/veladraft-qwen3vl8b-200k-dflash2",
                    "revision": "def63d3a364adfc0ebac4af59955ddb392b4fa04"},
        "dspark": {"repo": "khazic/veladraft-qwen3vl8b-200k-dspark",
                   "revision": "744db4cabb1c5d1b2f29f91a7da75882bc8f7820"},
    },
    "qwen36_35b": {
        "dflash": {"repo": "khazic/veladraft-qwen36-400k-dflash",
                   "revision": "fc147733febb85c10ec243b2fe8f249594451a4a"},
        "dflash2": {"repo": "khazic/veladraft-qwen36-400k-dflash2",
                    "revision": "3c4442f21fd57fd815c6ae07085367af8d81c41a"},
        "dspark": {"repo": "khazic/veladraft-qwen36-400k-dspark",
                   "revision": "4966dcaf9ed169861f1931b3c424bc9e9a11681f"},
    },
}
METHODS = ("ar", "dflash", "dflash2", "dspark")

DATASETS = {
    "hrbench": {"repo": "DreamMr/HR-Bench",
                "revision": "83b9013d6293b85dc507e87199ca52517536939c"},
    "mmlongbench": {"repo": "yubo2333/MMLongBench-Doc",
                    "revision": "2ff6aa9237fc777b6627dc57a486e9225ac5fb86"},
    # ModelScope mirror of lmms-lab/Video-MME (videos are not on HF without the zip chunks).
    "videomme": {"repo": "lmms-lab/Video-MME", "revision": "master",
                 "files": ["videomme/test-00000-of-00001.parquet",
                           "videos_chunked_01.zip", "videos_chunked_02.zip"]},
}

# Locked Phase-2 protocol (AGENT.md section 4).
PROTOCOL = {
    "repeats": 2,
    "warmup_passes": 1,          # one untimed pass over the cell's requests per engine
    "max_model_len": 32768,
    "max_new_tokens": 512,
    "temperature": 0.0,
    "seed": 42,
    "sample_seed": 42,
    "samples_per_cell": 32,
    "enable_prefix_caching": False,
    "mm_processor_cache_gb": 0,
    "gpu_memory_utilization": 0.85,
    "chat_template_kwargs": {"enable_thinking": False},
    "prompt_mode_default": "non_thinking",
    "omp_threads": 4,
    "spec_tokens": 7,            # B=8
}

LONG_DESCRIPTION_PROMPT = (
    "Describe the visual content in detail. Cover every visible object, person, text, "
    "layout and relationship, and explain what is happening. Write at least several "
    "paragraphs.")
DOC_SUMMARY_PROMPT = (
    "These are consecutive pages of one document. Write a detailed summary of the "
    "document across all pages: its purpose, the main sections, the key facts, numbers "
    "and tables, and how the pages relate to each other.")
VIDEO_DESCRIPTION_PROMPT = (
    "These are frames sampled uniformly from one video, in order. Describe the video "
    "in detail: the setting, the people and objects, the actions and events in "
    "temporal order, and any visible text.")

# Stage 1 (BS=1) visual-budget grid.  (task, prompt_mode) -> budgets / frames.
STAGE1 = {
    ("hrbench_4k", "native_qa"): {"budgets": [1024, 2048, 4096, 8192]},
    ("hrbench_4k", "long_desc"): {"budgets": [1024, 2048, 4096, 8192]},
    ("hrbench_8k", "native_qa"): {"budgets": [1024, 2048, 4096, 8192]},
    ("hrbench_8k", "long_desc"): {"budgets": [1024, 2048, 4096, 8192]},
    ("mmlongbench", "long_summary"): {"budgets": [1024, 2048, 4096, 8192, 16384],
                                      "frames": {1024: 2, 2048: 4, 4096: 8, 8192: 16, 16384: 16}},
    ("videomme", "native_mcq"): {"budgets": [1024, 2048, 4096, 8192, 16384],
                                 "frames": {1024: 8, 2048: 16, 4096: 32, 8192: 64, 16384: 64}},
    ("videomme", "long_desc"): {"budgets": [1024, 2048, 4096, 8192, 16384],
                                "frames": {1024: 8, 2048: 16, 4096: 32, 8192: 64, 16384: 64}},
    ("coco_long_form", "long_desc"): {"budgets": [512, 1024, 2048, 4096, 8192]},
}

# Stage 2 (BS axis) slices.
STAGE2 = {
    "batch_sizes": [1, 4, 8, 16, 32, 64, 128],
    "slices": [
        {"task": "coco_long_form", "prompt_mode": "long_desc", "budget": 512, "frames": 1},
        {"task": "videomme", "prompt_mode": "long_desc", "budget": 2048, "frames": 16},
        {"task": "mmlongbench", "prompt_mode": "long_summary", "budget": 4096, "frames": 8},
    ],
    "min_requests": 64,
}

# Stage 3 block sweep: B = K + 1.
STAGE3_BLOCKS = [2, 4, 8, 16]
