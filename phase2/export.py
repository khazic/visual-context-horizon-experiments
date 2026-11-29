"""CPU export of the six published drafters to the native vLLM layout.

    python -m phase2.export

Writes ``$P2_ASSETS/exports/<target>/<method>/`` (config.json, model.safetensors,
export_receipt.json) and ``$P2_ASSETS/exports/exports.json``.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from phase2 import settings

FAMILY = {"qwen3vl_8b": "qwen3vl8b", "qwen36_35b": "qwen36"}


def main() -> int:
    assets = settings.assets_root()
    receipts = json.loads((assets / "download_receipts.json").read_text())
    by_key = {(r["target"], r["method"]): r for r in receipts.get("drafters", [])}
    out = {}
    failed = 0
    for target, methods in settings.DRAFTERS.items():
        for method in methods:
            source = by_key.get((target, method))
            dest = assets / "exports" / target / method
            entry = {"repo": methods[method]["repo"], "revision": methods[method]["revision"],
                     "path": str(dest)}
            if source:
                entry["checkpoint_sha256"] = source["sha256"]
            receipt = dest / "export_receipt.json"
            if not receipt.is_file():
                ckpt = assets / "checkpoints" / target / method / "ckpt_final.pt"
                script = settings.REPO / "phase2" / "native" / FAMILY[target] / "export_checkpoint.py"
                result = subprocess.run([sys.executable, str(script), "--method", method, str(ckpt), str(dest)],
                                        capture_output=True, text=True)
                if result.returncode:
                    print("[EXPORT FAIL] %s/%s\n%s" % (target, method, result.stderr[-3000:]), flush=True)
                    entry["error"] = result.stderr[-2000:]
                    failed += 1
                    out.setdefault(target, {})[method] = entry
                    continue
            data = json.loads(receipt.read_text())
            entry.update(step=data.get("step"), model_safetensors_sha256=data.get("model_safetensors_sha256"),
                         tensor_count=data.get("tensor_count"), source_sha256=data.get("source_sha256"))
            out.setdefault(target, {})[method] = entry
            print("[EXPORT OK] %s/%s step=%s" % (target, method, data.get("step")), flush=True)
    (assets / "exports").mkdir(parents=True, exist_ok=True)
    (assets / "exports" / "exports.json").write_text(json.dumps(out, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
