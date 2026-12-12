"""学習用のタイルを作る。生徒の train の絵ごとに、本番と同じ 1段目（生徒）→ 2段目の入力を作り、256 のタイルを 4 枚切り出す
（3 枚は隠れた所を中心に、1 枚は中身のある所をランダムに）。原点は 4 の倍数（位相の入力が本番とそろう）。

    python -m training.refiner.prep --help

1 枚の絵 → OUT_DIR/<name>.npz: x uint8 (n,14,256,256) = 元の絵4・粗い層4・他の部位の最大alpha1・教師4・教師で見た見えている割合1、
suma float16 (n,1,256,256)、pos int (n,2)（原点 y,x）、layer int (n)。
"""
import argparse
import os
from functools import partial

from i_seethrough import pipeline
from .. import teachers
import time
from multiprocessing import Pool

import numpy as np

T = 256


def work(args, options):
    name, out, seed = args
    path = os.path.join(out, name + ".npz")
    if os.path.exists(path):
        return name, "skip"
    global _S
    if "_S" not in globals():
        _S = teachers.sessions(options, threads=1)
    canvas, teacher = teachers.load_teacher(options.teachers, name)
    src = canvas.astype(np.float32).transpose(2, 0, 1) / 255
    coarse, _ = pipeline.stage1(canvas, _S.body, _S.head)
    coarse, omax, suma = pipeline.stage2_inputs(coarse)
    wt = pipeline.visible_weights(teacher[:, 3], src[3])
    H, W = src.shape[1:]
    ph, pw = max(0, T - H), max(0, T - W)
    pad = lambda a: np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, ph), (0, pw)], mode="edge") if (ph or pw) else a
    src, coarse, suma, teacher, wt = pad(src), pad(coarse), pad(suma), pad(teacher), pad(wt)
    omax = [pad(o) for o in omax]
    Hp, Wp = src.shape[1:]
    rng = np.random.default_rng(seed)
    hid = (teacher[:, 3] > 0.5) & (wt < 0.3) & (coarse[:, 3] > 0.05)
    counts = hid.reshape(len(pipeline.TAGS), -1).sum(1)
    picks = []
    if counts.sum() > 1000:
        p = counts / counts.sum()
        for _ in range(3):
            k = int(rng.choice(len(p), p=p))
            ys, xs = np.nonzero(hid[k]); i = rng.integers(len(ys))
            picks.append((k, ys[i], xs[i]))
    nonempty = [k for k in range(len(pipeline.TAGS)) if coarse[k, 3].max() > 0.05]
    while len(picks) < 4 and nonempty:
        k = int(rng.choice(nonempty))
        ys, xs = np.nonzero(coarse[k, 3] > 0.05); i = rng.integers(len(ys))
        picks.append((k, ys[i], xs[i]))
    if not picks:
        raise ValueError(f"No foreground predictions for {name}")
    xs_, sums, pos, lay = [], [], [], []
    for k, cy, cx in picks:
        y0 = int(np.clip(cy - T // 2 + rng.integers(-48, 49), 0, Hp - T)) // 4 * 4
        x0 = int(np.clip(cx - T // 2 + rng.integers(-48, 49), 0, Wp - T)) // 4 * 4
        sl = (slice(None), slice(y0, y0 + T), slice(x0, x0 + T))
        x = np.concatenate([src[sl], coarse[k][sl], omax[k][sl], teacher[k][sl], wt[k][None][sl]], 0)
        xs_.append(np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8))
        sums.append(suma[sl].astype(np.float16)); pos.append((y0, x0)); lay.append(k)
    np.savez_compressed(path + ".tmp.npz", x=np.stack(xs_), suma=np.stack(sums), pos=np.array(pos), layer=np.array(lay))
    os.replace(path + ".tmp.npz", path)
    return name, len(picks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    teachers.add_inputs(ap)
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--set", default="train", choices=["train","valA"], help="train / valA（途中の損失を見る用。B は作らない）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    train, val = teachers.split(a.split)
    names = train if a.set == "train" else val[1::2]
    if not names:
        ap.error("Empty subset. Use at least two validation files for valA")
    names = names[:a.limit] if a.limit else names
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (n, r) in enumerate(pool.imap_unordered(partial(work, options=a), [(n, a.out, j) for j, n in enumerate(names)])):
            if (i + 1) % 25 == 0 or i + 1 == len(names):
                print(f"{i + 1}/{len(names)} {time.time() - t0:.0f}s", flush=True)
