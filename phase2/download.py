"""Phase-2 asset download: drafters, HR-Bench, MMLongBench-Doc and Video-MME.

Large files are fetched with ranged parallel curl (the site proxy limits each
connection, not the aggregate).  Every file lands under ``$P2_ASSETS``; a JSON
receipt with repo, revision, size and SHA256 is written next to the assets.

    python -m phase2.download [--only drafters,hrbench,mmlongbench,videomme]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from phase2 import settings

HF = "https://huggingface.co"
MS = "https://modelscope.cn"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _token():
    token = os.environ.get("HF_TOKEN")
    path = os.environ.get("HF_TOKEN_PATH")
    if not token and path and Path(path).is_file():
        token = Path(path).read_text().strip()
    return token


def _token_header() -> list:
    token = _token()
    return ["-H", "Authorization: Bearer %s" % token] if token else []


def remote_size(url: str, hf: bool) -> int:
    command = ["curl", "-sIL", "--max-time", "60"] + (_token_header() if hf else []) + [url]
    out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    size = None
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            size = int(line.split(":", 1)[1].strip())
        if line.lower().startswith("x-linked-size:"):
            size = int(line.split(":", 1)[1].strip())
    if not size:
        raise RuntimeError("no content-length for %s" % url)
    return size


def fetch(url: str, dest: Path, size: int = None, parts: int = 8, hf: bool = True) -> Path:
    """Ranged parallel curl into dest.part.N, then concatenate and size-check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if size is None:
        size = remote_size(url, hf)
    if dest.is_file() and dest.stat().st_size == size:
        return dest
    parts = max(1, min(parts, size // (32 << 20) or 1))
    step = (size + parts - 1) // parts
    ranges = [(i * step, min(size, (i + 1) * step) - 1) for i in range(parts)]
    headers = _token_header() if hf else []

    def one(index_range):
        index, (start, end) = index_range
        part = dest.with_name(dest.name + ".part%02d" % index)
        want = end - start + 1
        for attempt in range(200):
            have = part.stat().st_size if part.is_file() else 0
            if have == want:
                return part
            if have > want:
                part.unlink()
                have = 0
            # Restart a connection that stalls: the proxy leaves some streams
            # crawling far below the per-connection cap.  Only a 206 partial
            # response is appended (a server that ignores Range sends the whole
            # file from byte 0, which must not land in the middle of a part).
            chunk = part.with_name(part.name + ".try")
            command = (["curl", "-sSL", "--retry", "5", "--speed-limit", "500000",
                        "--speed-time", "20", "-w", "%{http_code}", "-o", str(chunk),
                        "-r", "%d-%d" % (start + have, end)] + headers + [url])
            status = subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip()
            if chunk.is_file():
                if status.endswith("206") and chunk.stat().st_size <= want - have:
                    with open(part, "ab") as handle, open(chunk, "rb") as src:
                        while True:
                            block = src.read(16 << 20)
                            if not block:
                                break
                            handle.write(block)
                chunk.unlink()
            time.sleep(min(10, attempt))
        raise RuntimeError("part %d of %s failed" % (index, dest))

    with cf.ThreadPoolExecutor(max_workers=parts) as pool:
        files = list(pool.map(one, enumerate(ranges)))
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as out:
        for part in files:
            with open(part, "rb") as handle:
                while True:
                    block = handle.read(64 << 20)
                    if not block:
                        break
                    out.write(block)
    if tmp.stat().st_size != size:
        raise RuntimeError("size mismatch for %s" % dest)
    tmp.rename(dest)
    for part in files:
        part.unlink()
    return dest


def hf_json(path: str) -> dict:
    request = urllib.request.Request(HF + path)
    if _token():
        request.add_header("Authorization", "Bearer %s" % _token())
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def lfs_sha256(repo: str, revision: str, filename: str, kind: str):
    prefix = "models" if kind == "model" else "datasets"
    url = "%s/api/%s/%s/paths-info/%s" % (HF, prefix, repo, revision)
    request = urllib.request.Request(url, data=json.dumps({"paths": [filename]}).encode(),
                                     headers={"Content-Type": "application/json"})
    if _token():
        request.add_header("Authorization", "Bearer %s" % _token())
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            entry = json.load(response)[0]
        return (entry.get("lfs") or {}).get("oid")
    except Exception:
        return None


def hf_file(repo: str, revision: str, filename: str, dest: Path, kind: str = "model",
            parts: int = 8) -> dict:
    prefix = "" if kind == "model" else "datasets/"
    url = "%s/%s%s/resolve/%s/%s" % (HF, prefix, repo, revision, filename)
    expected = lfs_sha256(repo, revision, filename, kind)
    for attempt in range(3):
        fetch(url, dest, parts=parts, hf=True)
        digest = sha256(dest)
        if expected is None or digest == expected:
            break
        print("sha256 mismatch for %s (attempt %d); refetching" % (dest, attempt), flush=True)
        dest.unlink()
    else:
        raise RuntimeError("sha256 mismatch for %s" % dest)
    return {"repo": repo, "revision": revision, "file": filename, "path": str(dest),
            "size": dest.stat().st_size, "sha256": digest, "lfs_sha256": expected}


def drafters(root: Path) -> list:
    receipts = []
    jobs = []
    for target, methods in settings.DRAFTERS.items():
        for method, entry in methods.items():
            info = hf_json("/api/models/%s" % entry["repo"])
            revision = entry.get("revision") or info["sha"]
            dest = root / "checkpoints" / target / method / "ckpt_final.pt"
            jobs.append((target, method, entry["repo"], revision, dest))
    for target, method, repo, revision, dest in jobs:
        receipt = hf_file(repo, revision, "ckpt/ckpt_final.pt", dest)
        receipt.update(target=target, method=method)
        print("drafter", target, method, revision, receipt["sha256"], flush=True)
        receipts.append(receipt)
    return receipts


def hrbench(root: Path) -> list:
    spec = settings.DATASETS["hrbench"]
    return [hf_file(spec["repo"], spec["revision"], name, root / "hrbench" / name,
                    kind="dataset", parts=12)
            for name in ("hr_bench_4k.parquet", "hr_bench_8k.parquet")]


def mmlongbench(root: Path) -> list:
    spec = settings.DATASETS["mmlongbench"]
    info = hf_json("/api/datasets/%s/revision/%s" % (spec["repo"], spec["revision"]))
    names = [s["rfilename"] for s in info["siblings"]
             if s["rfilename"].endswith((".pdf", ".parquet"))]
    receipts = []

    def one(name):
        return hf_file(spec["repo"], spec["revision"], name, root / "mmlongbench" / name,
                       kind="dataset", parts=2)

    with cf.ThreadPoolExecutor(max_workers=8) as pool:
        for receipt in pool.map(one, names):
            receipts.append(receipt)
    return receipts


def videomme(root: Path) -> list:
    spec = settings.DATASETS["videomme"]
    receipts = []
    for name in spec["files"]:
        url = "%s/api/v1/datasets/%s/repo?Revision=%s&FilePath=%s" % (
            MS, spec["repo"], spec["revision"], name)
        dest = root / "videomme" / name
        fetch(url, dest, parts=8, hf=False)
        receipts.append({"repo": "modelscope:" + spec["repo"], "revision": spec["revision"],
                         "file": name, "path": str(dest), "size": dest.stat().st_size,
                         "sha256": sha256(dest)})
        print("videomme", name, dest.stat().st_size, flush=True)
    return receipts


STEPS = {"drafters": drafters, "hrbench": hrbench, "mmlongbench": mmlongbench,
         "videomme": videomme}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=",".join(STEPS))
    args = parser.parse_args(argv)
    root = settings.assets_root()
    receipt_path = root / "download_receipts.json"
    receipts = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    failed = []
    for name in args.only.split(","):
        started = time.time()
        try:
            receipts[name] = STEPS[name](root)
            print("[DOWNLOAD OK] %s %.0fs" % (name, time.time() - started), flush=True)
        except Exception as error:  # keep going; report at the end
            failed.append(name)
            print("[DOWNLOAD FAIL] %s: %s" % (name, error), flush=True)
        receipt_path.write_text(json.dumps(receipts, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
