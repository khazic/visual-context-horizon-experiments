"""Materialise the Phase-2 workloads (32 samples per source, sample_seed 42).

Small files (decoded images, rendered PDF pages, video frames) go to
``$P2_SCRATCH`` (node-local tmpfs); the manifest goes to ``$P2_RUNS``.

Sources and the natural way each reaches a high visual budget:
  hrbench_4k / hrbench_8k   native 4K / 8K single images (downsampled to the budget)
  mmlongbench               2 / 4 / 8 / 16 rendered pages of one PDF
  videomme                  64 uniformly sampled frames (8 / 16 / 32 / 64 used)
  coco_long_form            Phase-1 COCO images (synthetically upscaled control)

    python -m phase2.prepare_data [--only hrbench,mmlongbench,videomme,coco]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from phase2 import settings

N = settings.PROTOCOL["samples_per_cell"]
SEED = settings.PROTOCOL["sample_seed"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _image_record(path: Path) -> dict:
    from PIL import Image
    with Image.open(path) as image:
        width, height = image.size
    return {"path": str(path), "sha256": sha256(path), "width": width, "height": height}


def _decode(value) -> bytes:
    if isinstance(value, dict):
        value = value.get("bytes") or value.get("path")
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return base64.b64decode(value)


def _save_rgb(data: bytes, path: Path) -> dict:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(io.BytesIO(data)) as image:
        image.convert("RGB").save(path, format="PNG", compress_level=1)
    return _image_record(path)


def hrbench(assets: Path, scratch: Path) -> dict:
    import pyarrow.parquet as pq
    out = {}
    for split in ("4k", "8k"):
        table = pq.read_table(assets / "hrbench" / ("hr_bench_%s.parquet" % split))
        rows = sorted(table.to_pylist(), key=lambda row: int(row["index"]))
        picked = sorted(random.Random(SEED).sample(rows, N), key=lambda row: int(row["index"]))
        samples = []
        for row in picked:
            image = _save_rgb(_decode(row["image"]),
                              scratch / "hrbench" / split / ("%05d.png" % int(row["index"])))
            options = "\n".join("%s. %s" % (letter, row[letter]) for letter in "ABCD")
            samples.append({
                "id": "hrbench_%s:%05d" % (split, int(row["index"])),
                "images": [image],
                "question": "%s\n%s\nAnswer with the option letter only." % (row["question"], options),
                "answer": row["answer"],
                "source": {"repo": settings.DATASETS["hrbench"]["repo"],
                           "revision": settings.DATASETS["hrbench"]["revision"],
                           "split": split, "index": int(row["index"]),
                           "category": row.get("category")},
            })
        out["hrbench_" + split] = samples
    return out


def mmlongbench(assets: Path, scratch: Path, pages: int = 16) -> dict:
    import fitz  # pymupdf
    import pyarrow.parquet as pq
    root = assets / "mmlongbench"
    rows = pq.read_table(root / "data" / "train-00000-of-00001.parquet").to_pylist()
    by_doc = {}
    for row in rows:
        by_doc.setdefault(row["doc_id"], []).append(row)
    eligible = []
    for doc_id in sorted(by_doc):
        pdf = root / "documents" / doc_id
        if not pdf.is_file():
            continue
        with fitz.open(pdf) as document:
            if document.page_count >= pages:
                eligible.append(doc_id)
    rng = random.Random(SEED)
    picked = sorted(rng.sample(eligible, N))
    samples = []
    for doc_id in picked:
        question = sorted(by_doc[doc_id], key=lambda row: str(row["question"]))[0]
        folder = scratch / "mmlongbench" / Path(doc_id).stem
        folder.mkdir(parents=True, exist_ok=True)
        images = []
        with fitz.open(root / "documents" / doc_id) as document:
            for index in range(pages):
                page = document[index]
                # Render at a resolution that covers the largest per-page budget
                # (1024 tokens = ~1 MP); requests downsample from here.
                zoom = max(1.0, (1.2e6 / max(1.0, page.rect.width * page.rect.height)) ** 0.5)
                pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                path = folder / ("page-%02d.png" % index)
                pixmap.save(str(path))
                images.append(_image_record(path))
        samples.append({
            "id": "mmlongbench:%s" % Path(doc_id).stem,
            "images": images,
            "question": question["question"],
            "answer": question.get("answer"),
            "source": {"repo": settings.DATASETS["mmlongbench"]["repo"],
                       "revision": settings.DATASETS["mmlongbench"]["revision"],
                       "doc_id": doc_id, "doc_type": question.get("doc_type"),
                       "pages_used": "first %d" % pages},
        })
    return {"mmlongbench": samples}


def _frames(video: Path, folder: Path, count: int) -> list:
    duration = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(video)],
        check=True, capture_output=True, text=True).stdout.strip())
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for index in range(count):
        stamp = duration * (index + 0.5) / count
        path = folder / ("frame-%02d.png" % index)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % stamp, "-i", str(video),
                        "-frames:v", "1", str(path)], check=True)
        if not path.is_file():
            raise RuntimeError("no frame at %.1fs in %s" % (stamp, video))
        images.append(_image_record(path))
    return images


def videomme(assets: Path, scratch: Path, frames: int = 64) -> dict:
    import pyarrow.parquet as pq
    root = assets / "videomme"
    videos = scratch / "videomme" / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    for name in settings.DATASETS["videomme"]["files"]:
        if name.endswith(".zip"):
            with zipfile.ZipFile(root / name) as archive:
                for member in archive.namelist():
                    if member.endswith(".mp4") and not (videos / Path(member).name).is_file():
                        with archive.open(member) as src, open(videos / Path(member).name, "wb") as dst:
                            shutil.copyfileobj(src, dst, 16 << 20)
    annotation = pq.read_table(root / "videomme" / "test-00000-of-00001.parquet").to_pylist()
    by_video = {}
    for row in annotation:
        by_video.setdefault(row["videoID"], []).append(row)
    available = sorted(v for v in by_video if (videos / ("%s.mp4" % v)).is_file())
    rng = random.Random(SEED)
    picked = sorted(rng.sample(available, N))
    samples = []
    for video_id in picked:
        questions = sorted(by_video[video_id], key=lambda row: row["question_id"])
        question = questions[0]
        images = _frames(videos / ("%s.mp4" % video_id), scratch / "videomme" / "frames" / video_id, frames)
        options = "\n".join(question["options"])
        samples.append({
            "id": "videomme:%s" % video_id,
            "images": images,
            "question": "%s\n%s\nAnswer with the option letter only." % (question["question"], options),
            "answer": question["answer"],
            "source": {"repo": "modelscope:" + settings.DATASETS["videomme"]["repo"],
                       "video_id": video_id, "question_id": question["question_id"],
                       "duration": question.get("duration"), "domain": question.get("domain")},
        })
    return {"videomme": samples}


def coco(scratch: Path) -> dict:
    """Phase-1 coco_long_form images (same pool and prompt as Phase-1)."""
    root = Path(os.environ.get("P2_COCO_DIR", ""))
    if not root.is_dir():
        raise FileNotFoundError("set P2_COCO_DIR to the Phase-1 long_form/images directory")
    names = sorted(path.name for path in root.glob("*.jpg"))
    picked = sorted(random.Random(SEED).sample(names, N))
    samples = []
    for name in picked:
        samples.append({
            "id": "coco_long_form:%s" % Path(name).stem,
            "images": [_image_record(root / name)],
            "question": None,
            "answer": None,
            "source": {"dataset": "COCO 2017 val (Phase-1 long_form pool)", "file": name},
        })
    # The renderer-spike gate re-uses Phase-1's first 24 images in id order.
    gate = sorted(names)[:24]
    return {"coco_long_form": samples,
            "coco_gate": [{"id": "coco_long_form:%s" % Path(name).stem,
                           "images": [_image_record(root / name)], "question": None,
                           "answer": None, "source": {"file": name}} for name in gate]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="hrbench,mmlongbench,videomme,coco")
    args = parser.parse_args(argv)
    assets, scratch = settings.assets_root(), settings.scratch_root() / "data"
    out_path = settings.runs_root() / "manifest.json"
    manifest = json.loads(out_path.read_text()) if out_path.is_file() else {"samples": {}}
    for name in args.only.split(","):
        if name == "coco":
            manifest["samples"].update(coco(scratch))
        else:
            manifest["samples"].update(globals()[name](assets, scratch))
        manifest["counts"] = {key: len(value) for key, value in manifest["samples"].items()}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=1))
        print("[PREPARE OK]", name, manifest["counts"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
