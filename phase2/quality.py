"""Lossless-quality check for long generations: ROUGE-L and BERTScore of SD vs AR.

    python -m phase2.quality phase1 <native-evidence.tar.gz>   # Phase-1 long_form outputs
    python -m phase2.quality phase2                            # Phase-2 long-output cells

Greedy SD is lossless in exact arithmetic, but BF16 kernels with different
batch shapes (verification of K+1 tokens vs one-token decode) flip near-tied
argmaxes, after which the continuations diverge.  These scores measure how far
apart the two texts end up.  Writes or extends results/phase2/long_form_quality.csv.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

from phase2 import settings

COLUMNS = ["source", "target", "method", "dataset_regime", "prompt_mode", "budget", "frames", "n_pairs",
           "token_exact_fraction", "rouge_l_f_mean", "bertscore_f1_mean", "bertscore_model",
           "ar_output_tokens_mean", "sd_output_tokens_mean"]


def scorer():
    from rouge_score import rouge_scorer
    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def bertscore(cands, refs):
    from bert_score import score
    model = os.environ.get("P2_BERTSCORE_MODEL", "/llm-align/liuchonghan/models/roberta-large")
    device = os.environ.get("P2_BERTSCORE_DEVICE", "cpu")
    _, _, f1 = score(cands, refs, model_type=model, num_layers=17, device=device, batch_size=32,
                     lang=None, verbose=False)
    return [float(x) for x in f1], Path(model).name


def summarize(groups, source):
    rouge = scorer()
    out = []
    for key, pairs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        target, method, regime, mode, budget, frames = key
        cands = [s["text"] for _, s in pairs]
        refs = [a["text"] for a, _ in pairs]
        rl = [rouge.score(r, c)["rougeL"].fmeasure for r, c in zip(refs, cands)]
        f1, model = bertscore(cands, refs)
        out.append({
            "source": source, "target": target, "method": method, "dataset_regime": regime, "prompt_mode": mode,
            "budget": budget, "frames": frames, "n_pairs": len(pairs),
            "token_exact_fraction": sum(int(a["tokens"] == s["tokens"]) for a, s in pairs) / len(pairs),
            "rouge_l_f_mean": sum(rl) / len(rl), "bertscore_f1_mean": sum(f1) / len(f1), "bertscore_model": model,
            "ar_output_tokens_mean": sum(len(a["tokens"]) for a, _ in pairs) / len(pairs),
            "sd_output_tokens_mean": sum(len(s["tokens"]) for _, s in pairs) / len(pairs)})
        print("[quality]", out[-1], flush=True)
    return out


def phase1(archive: Path):
    groups = defaultdict(list)
    with tarfile.open(archive) as tar:
        members = {m.name: m for m in tar.getmembers() if m.name.endswith(".json") and "/v" in m.name}
        stages = defaultdict(dict)
        for name, member in members.items():
            base = Path(name).name
            if not (base.startswith("ar_r") or base.startswith("sd_r")):
                continue
            budget = int(Path(name).parent.name.split(".")[0][1:])
            data = json.load(tar.extractfile(member))
            stages[(budget, base[:2], base[4])] = {
                (r["id"], r.get("turn")): r for r in data["rows"]
                if str(r["id"]).startswith("long_form:") and r.get("phase") != "warmup"}
        for (budget, arm, repeat), rows in stages.items():
            if arm != "sd":
                continue
            ar = stages.get((budget, "ar", repeat), {})
            for key, sd in rows.items():
                if key in ar:
                    a, s = ar[key], sd
                    a = dict(a, tokens=_ids(a["tokens"]))
                    s = dict(s, tokens=_ids(s["tokens"]))
                    groups[("qwen3vl_8b", "dflash", "coco_long_form", "long_desc", budget, 1)].append((a, s))
    return summarize(groups, "phase1_full")


def _ids(value):
    return json.loads(value) if isinstance(value, str) else list(value)


def phase2():
    groups = defaultdict(list)
    runs = settings.runs_root()
    for name in ("stage1a", "stage1b"):
        rows = []
        for path in sorted((runs / name / "rows").glob("*.jsonl")) if (runs / name / "rows").is_dir() else []:
            rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rows = [r for r in rows if r.get("status") == "complete" and r["prompt_mode"] in ("long_desc", "long_summary")]
        ar = {(r["target"], r["dataset_regime"], r["prompt_mode"], r["budget"], r["frames"], r["sample_id"],
               r["repeat"]): r for r in rows if r["method"] == "ar"}
        for r in rows:
            if r["method"] == "ar" or r["repeat"] != 0:
                continue
            a = ar.get((r["target"], r["dataset_regime"], r["prompt_mode"], r["budget"], r["frames"], r["sample_id"], 0))
            if a:
                groups[(r["target"], r["method"], r["dataset_regime"], r["prompt_mode"], r["budget"],
                        r["frames"])].append((dict(a, tokens=a["token_ids"]), dict(r, tokens=r["token_ids"])))
    return summarize(groups, "phase2_stage1")


def write(rows):
    path = settings.results_root() / "long_form_quality.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if path.is_file():
        with open(path) as handle:
            existing = [r for r in csv.DictReader(handle) if r["source"] not in {x["source"] for x in rows}]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in existing + rows:
            writer.writerow(row)


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    rows = phase1(Path(args[1])) if args[0] == "phase1" else phase2()
    write(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
