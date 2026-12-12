"""Prepare the depth student dataset from aligned layer and depth archives."""
from functools import partial
import argparse
import io
import os
import tarfile
from multiprocessing import Pool

import numpy as np
from PIL import Image

from i_seethrough import pipeline
from .. import teachers

TAGS = pipeline.TAGS
DEPTH_TAGS = [t for t in TAGS if t != "head"]


def planes_to_frame(planes, frame, weight=None):
    """(K,H,W) float 0..1 → (K,384,192) float。面積平均（weight があれば weight 付き平均）。"""
    H, W, ox, oy, nw, nh = frame
    out = np.zeros((len(planes), 384, 192), np.float32)
    for k, p in enumerate(planes):
        if weight is not None:
            num = np.asarray(Image.fromarray((p * weight[k]).astype(np.float32), "F").resize((nw, nh), Image.BOX))
            den = np.asarray(Image.fromarray(weight[k].astype(np.float32), "F").resize((nw, nh), Image.BOX))
            small = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 0)
        else:
            small = np.asarray(Image.fromarray(p.astype(np.float32), "F").resize((nw, nh), Image.BOX))
        out[k, oy:oy + nh, ox:ox + nw] = small
    return out


_S = {}


def one_inputs(name, options):
    path = os.path.join(options.out, name + ".npz")
    if os.path.exists(path):
        return name, "skip"
    if "body" not in _S:
        sessions = teachers.sessions(options, threads=2)
        _S["body"], _S["head"] = sessions.body, sessions.head
    canvas, teacher = teachers.load_teacher(options.teachers, name)
    H, W = canvas.shape[:2]
    src, _, ox, oy, nw, nh = pipeline.letterbox(canvas, 384, 192)
    frame = [H, W, ox, oy, nw, nh]
    coarse, _ = pipeline.stage1(canvas, _S["body"], _S["head"])
    stu = planes_to_frame(coarse[:, 3], frame)
    tea = planes_to_frame(teacher[:, 3], frame)
    q = lambda a: np.clip(np.round(a * 255), 0, 255).astype(np.uint8)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, src=src.transpose(2, 0, 1), stu=q(stu), tea=q(tea), frame=np.array(frame, np.int32))
    os.replace(tmp, path)
    return name, "ok"


def one_depth(name, options):
    path = os.path.join(options.out, name + ".npz")
    if not os.path.exists(path):
        return name, "no inputs"
    d = dict(np.load(path))
    if "depth" in d:
        return name, "skip"
    archive = os.path.join(options.depth, name + ".tar")
    files = {}
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            parts = m.name.split("/")
            if len(parts) == 2 and m.isfile():
                files[parts[1]] = tar.extractfile(m).read()
    H, W = int(d["frame"][0]), int(d["frame"][1])
    _, teacher = teachers.load_teacher(options.teachers, name)
    planes, weights, have = [], [], []
    for tg in DEPTH_TAGS:
        f = files.get(f"{tg}_depth.png")
        a = teacher[TAGS.index(tg), 3]
        if f is None or a.max() < 0.5:
            planes.append(np.zeros((H, W), np.float32)); weights.append(np.zeros((H, W), np.float32)); have.append(0)
            continue
        dep = Image.open(io.BytesIO(f)).convert("F").resize((W, H), Image.BILINEAR)
        planes.append(np.asarray(dep) / 255); weights.append((a > 0.5).astype(np.float32)); have.append(1)
    if not any(have):
        raise ValueError(f"No usable depth targets for {name}")
    dep = planes_to_frame(np.stack(planes), [H, W] + [int(x) for x in d["frame"][2:]], weight=np.stack(weights))
    d["depth"] = np.clip(np.round(dep * 255), 0, 255).astype(np.uint8)
    d["dmask"] = np.array(have, np.uint8)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **d)
    os.replace(tmp, path)
    return name, "ok"


def prepare(name, options):
    one_inputs(name, options)
    return one_depth(name, options)


def main():
    ap = argparse.ArgumentParser()
    teachers.add_inputs(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", required=True, help="Directory of depth TARs")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    train, val = teachers.split(a.split)
    os.makedirs(a.out, exist_ok=True)
    counts = {}
    with Pool(a.workers) as pool:
        for name, status in pool.imap_unordered(partial(prepare, options=a), train + val):
            counts[status] = counts.get(status, 0) + 1
    print(counts)


if __name__ == "__main__":
    main()
