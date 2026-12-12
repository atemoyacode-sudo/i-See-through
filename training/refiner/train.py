"""Train a guided tile refiner. R2 anchors alpha to a frozen initial checkpoint."""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import model as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True)
    ap.add_argument("--val_tiles", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=80)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--save_every", type=float, default=20, help="minutes")
    ap.add_argument("--limit_files", type=int, default=0)
    ap.add_argument("--keep_alpha", type=float, default=0,
                    help="Weight for the L1 loss against the frozen initial alpha predictions")
    ap.add_argument("--initial", help="Initial refiner state dict (.pt). Omit for random initialization.")
    ap.add_argument("--max_steps", type=int, default=0, help="Optional step cap for short runs")
    a = ap.parse_args()
    if a.keep_alpha > 0 and not a.initial:
        ap.error("--keep_alpha needs --initial pointing to the frozen reference weights")
    if a.minutes <= 0 or a.batch <= 0:
        ap.error("Use a positive time budget and batch size")
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    def load_dir(d, limit=0):
        files = sorted(glob.glob(os.path.join(d, "*.npz")))
        if limit:
            files = files[:limit]
        if not files:
            raise ValueError(f"No tile files in {d}")
        xs, ss = [], []
        for f in files:
            with np.load(f) as z:
                xs.append(z["x"])
                ss.append(z["suma"])
        return np.concatenate(xs), np.concatenate(ss), len(files)

    t0 = time.time()
    X, S, nf = load_dir(a.tiles, a.limit_files)
    VX, VS, nv = load_dir(a.val_tiles)
    print(f"tiles train {len(X)} from {nf} pictures, val {len(VX)} from {nv}; loaded in {time.time() - t0:.0f}s; device {dev}", flush=True)
    ph = ((np.arange(256, dtype=np.float32) + 0.5) / 4.0 % 1.0) * 2 - 1          # 原点は 4 の倍数なので位相は固定
    PHASE = torch.from_numpy(np.stack([np.repeat(ph[:, None], 256, 1), np.repeat(ph[None], 256, 0)]))[None].to(dev)

    def batch(Xa, Sa, idx, flip):
        x = torch.from_numpy(Xa[idx]).to(dev).float() / 255
        s = torch.from_numpy(Sa[idx].astype(np.float32)).to(dev)
        if flip is not None and flip.any():
            f = torch.from_numpy(flip).to(dev)
            x = torch.where(f[:, None, None, None], x.flip(-1), x); s = torch.where(f[:, None, None, None], s.flip(-1), s)
        tile = torch.cat([x[:, 0:4], x[:, 4:8], x[:, 8:9], s, PHASE.expand(len(idx), -1, -1, -1)], 1)
        return tile, x[:, 9:13], x[:, 13:14]

    def grads(t):
        return t[..., 1:, :] - t[..., :-1, :], t[..., :, 1:] - t[..., :, :-1]

    def losses(pred, teach, wt, ref_a=None):
        ta = teach[:, 3:4]
        w = ta * (1 - wt)
        l_rgb = (w * (pred[:, :3] - teach[:, :3]).abs()).sum() / (3 * w.sum() + 1e-6)
        (py, px), (ty, tx) = grads(pred[:, :3]), grads(teach[:, :3])
        wy, wx = torch.minimum(w[..., 1:, :], w[..., :-1, :]), torch.minimum(w[..., :, 1:], w[..., :, :-1])
        l_grad = ((wy * (py - ty).abs()).sum() + (wx * (px - tx).abs()).sum()) / (3 * (wy.sum() + wx.sum()) + 1e-6)
        ay, ax = grads(ta)
        edge = F.pad(ay.abs(), (0, 0, 0, 1)) + F.pad(ax.abs(), (0, 1, 0, 0))
        da = (pred[:, 3:4] - ta).abs()
        l_a = da.mean() + (edge.clamp(0, 1) * da).sum() / (edge.clamp(0, 1).sum() + 1e-6)
        if ref_a is not None:
            l_a = (pred[:, 3:4] - ref_a).abs().mean()
        return l_rgb, l_grad, l_a

    net = M.load(a.initial).to(dev)
    ref = None
    if a.keep_alpha > 0:
        ref = M.load(a.initial).to(dev).eval()
        for q in ref.parameters():
            q.requires_grad_(False)
    ALPHA_W = a.keep_alpha if a.keep_alpha > 0 else 1.0

    def ref_alpha(tile):
        if ref is None:
            return None
        with torch.no_grad():
            return ref(tile)[:, 3:4]
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    log = open(os.path.join(a.out, "metrics.jsonl"), "a")

    @torch.no_grad()
    def validate():
        net.eval(); tot = np.zeros(3); n = 0
        for i in range(0, len(VX), 32):
            idx = np.arange(i, min(i + 32, len(VX)))
            tile, teach, wt = batch(VX, VS, idx, None)
            tot += np.array([float(v) for v in losses(net(tile), teach, wt, ref_alpha(tile))]) * len(idx); n += len(idx)
        net.train()
        return (tot / n).round(5).tolist()

    v0 = validate()
    print("val before", v0, flush=True)
    log.write(json.dumps({"step": 0, "minutes": 0, "val": v0}) + "\n"); log.flush()
    t_start = time.time(); last_save = t_start; step = 0; run = np.zeros(3); nrun = 0
    budget = a.minutes * 60
    while True:
        el = time.time() - t_start
        if el > budget or (a.max_steps and step >= a.max_steps):
            break
        lr = a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, el / budget)))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.integers(0, len(X), a.batch)
        tile, teach, wt = batch(X, S, idx, rng.random(a.batch) < 0.5)
        l_rgb, l_grad, l_a = losses(net(tile), teach, wt, ref_alpha(tile))
        loss = l_rgb + 0.5 * l_grad + ALPHA_W * l_a
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        run += [l_rgb.item(), l_grad.item(), l_a.item()]; nrun += 1; step += 1
        if step % 200 == 0:
            rec = {"step": step, "minutes": round(el / 60, 1), "lr": round(lr, 6), "train": (run / nrun).round(5).tolist(),
                   "steps_per_s": round(step / el, 2)}
            if step % 1000 == 0:
                rec["val"] = validate()
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush(); run[:] = 0; nrun = 0
        if time.time() - last_save > a.save_every * 60:
            last_save = time.time()
            torch.save(net.net.state_dict(), os.path.join(a.out, f"step_{step}.pt"))
            M.export(M.load(os.path.join(a.out, f"step_{step}.pt")), os.path.join(a.out, f"refiner_{step}.onnx"))
            print("SAVED", step, flush=True)
    torch.save(net.net.state_dict(), os.path.join(a.out, "last.pt"))
    M.export(M.load(os.path.join(a.out, "last.pt")), os.path.join(a.out, "refiner_last.onnx"))
    vf = validate()
    log.write(json.dumps({"step": step, "minutes": round((time.time() - t_start) / 60, 1), "val": vf, "final": True}) + "\n")
    print("DONE", step, "val", vf, flush=True)


if __name__ == "__main__":
    main()
