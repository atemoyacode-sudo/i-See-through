"""Teacher archives and split files shared by both downstream models."""
import io
import json
from pathlib import Path
import tarfile

import numpy as np
from PIL import Image
from i_seethrough import TAGS, ModelSet, load_sessions


def split(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    train, val = (sorted(data[k]) for k in ("train", "val"))
    names = train + val
    if len(set(names)) != len(names):
        raise ValueError("Duplicate or overlapping filenames in split")
    if any(not s.endswith(".npz") or "/" in s or "\\" in s or ":" in s or s == ".npz" for s in names):
        raise ValueError("Expected NPZ basenames in split")
    train, val = ([s[:-4] for s in seq] for seq in (train, val))
    return train, val


def add_inputs(parser):
    parser.add_argument("--teachers", required=True, type=Path, help="Directory of teacher TARs")
    parser.add_argument("--split", required=True, help="Body training split.json")
    parser.add_argument("--body", required=True, help="Body ONNX")
    parser.add_argument("--head", required=True, help="Head ONNX")


def sessions(args, threads):
    return load_sessions(ModelSet(args.body, args.head), use_refiner=False, use_depth=False, threads=threads)


def load_teacher(folder, name):
    """→ canvas (H,W,4) uint8、teacher (24,4,H,W) float32（TAGS の順、無い部位は 0）。"""
    files = {}
    with tarfile.open(folder / (name + ".tar")) as tar:
        for m in tar.getmembers():
            parts = m.name.split("/")
            if m.isfile() and len(parts) == 2 and parts[1].endswith(".png"):
                files[parts[1][:-4]] = tar.extractfile(m).read()
    canvas = np.asarray(Image.open(io.BytesIO(files["src_img"])).convert("RGBA"))
    H, W = canvas.shape[:2]
    teacher = np.zeros((len(TAGS), 4, H, W), np.float32)
    for k, tg in enumerate(TAGS):
        if tg in files:
            im = np.asarray(Image.open(io.BytesIO(files[tg])).convert("RGBA"))
            if im.shape[:2] == (H, W):
                teacher[k] = im.transpose(2, 0, 1).astype(np.float32) / 255
    return canvas, teacher
