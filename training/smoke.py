"""Exercise all four training and export paths with synthetic teacher tensors only."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
from PIL import Image
from .coarse.student_model import BODY_TAGS, HEAD_TAGS


def pack(out, files):
    with tarfile.open(out, "w") as tar:
        for name, image in files.items():
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            member = tarfile.TarInfo("sample/" + name + ".png")
            member.size = stream.tell()
            stream.seek(0)
            tar.addfile(member, stream)


def fixtures(root):
    (root / "teachers").mkdir()
    (root / "depth_targets").mkdir()
    for index in range(4):
        a = np.zeros((256, 256, 4), np.uint8)
        a[40:210, 45:190] = [60 + index, 90, 140, 255]
        p = Image.fromarray(a)
        files = {"src_img": p, "src_head": p}
        for tag in BODY_TAGS + HEAD_TAGS:
            files[tag] = p
            if tag in HEAD_TAGS:
                files["head_res/" + tag] = p
        pack(root / "teachers" / f"{index}.tar", files)
        pack(root / "depth_targets" / f"{index}.tar", {
            tag + "_depth": Image.new("L", (256, 256), 30 + 5 * k + 7 * index)
            for k, tag in enumerate(BODY_TAGS + HEAD_TAGS) if tag != "head"
        })


def run(root):
    def call(module, *args):
        print("Testing", module, flush=True)
        subprocess.run([sys.executable, "-B", "-m", "training." + module,
                        *[str(x) for x in args]], check=True)

    fixtures(root)
    samples = root / "samples"
    split = root / "body" / "split.json"
    call("coarse.prepare_data", root / "teachers", samples)
    for part in ("body", "head"):
        call("coarse.train_stage1", "--data", samples, "--which", part,
             "--out", root / part, "--batch", 1, "--workers", 0, "--epochs", 1,
             "--aug", "strong", "--wd", 0.05, "--val_frac", 0.5, "--max_steps", 1,
             *(["--val_split", split] if part == "head" else []))
        assert json.loads((root / part / "metrics.jsonl").read_text())["step"] == 1
    args = ["--split", split, "--teachers", root / "teachers",
            "--body", root / "body/body.onnx", "--head", root / "head/head.onnx", "--workers", 1]
    for subset in ("train", "valA"):
        call("refiner.prep", root / subset, "--set", subset, *args)
    call("refiner.train", "--tiles", root / "train", "--val_tiles", root / "valA",
         "--batch", 1, "--max_steps", 1, "--out", root / "ref")
    call("refiner.train", "--tiles", root / "train", "--val_tiles", root / "valA",
         "--initial", root / "ref/last.pt", "--keep_alpha", 5,
         "--batch", 1, "--max_steps", 1, "--out", root / "r2")
    call("depth.prep", "--out", root / "targets", "--depth", root / "depth_targets", *args)
    call("depth.train", "--data", root / "targets", "--split", split, "--out", root / "depth",
         "--student", root / "body/best.pt", "--batch", 1, "--workers", 0, "--max_steps", 1)
    call("depth.export", root / "depth/best.pt", root / "depth/depth.onnx")
    for name in ("ref", "r2", "depth"):
        final = json.loads((root / name / "metrics.jsonl").read_text().splitlines()[-1])
        assert final["step"] == 1
    from i_seethrough import ModelSet, load_sessions, run as infer
    sessions = load_sessions(ModelSet(*(str(root / x) for x in (
        "body/body.onnx", "head/head.onnx", "r2/refiner_last.onnx", "depth/depth.onnx"))), threads=1)
    x = np.full((256, 256, 4), 128, dtype=np.uint8)
    result = infer(x, sessions)
    assert result.layers.shape == (24, 4, 256, 256) and np.isfinite(result.layers).all()
    assert result.depth.shape == (23, 256, 256) and np.isfinite(result.depth).all()
    print("PASS: all four exports loaded, finite RGBA and depth predictions.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="i-see-smoke-") as work:
        run(Path(work))
