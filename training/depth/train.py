"""Train the 23-plane depth student initialized from a body checkpoint."""
from pathlib import Path

from ..teachers import split
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from . import data as D
from .model import PartDepthNet

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", required=True, type=Path)
ap.add_argument("--split", required=True)
ap.add_argument("--student", required=True, help="Stage 1 body checkpoint (.pt)")
ap.add_argument("--minutes", type=float, default=90)
ap.add_argument("--batch", type=int, default=12)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--eval_every", type=int, default=300)
ap.add_argument("--max_steps", type=int, default=0)
ap.add_argument("--workers", type=int, default=0)
ap.add_argument("--resume", default="", help="この重みから続ける（optimizer の状態は保存していないので作り直す）")
ap.add_argument("--start_step", type=int, default=0, help="--resume の重みのステップ")
ap.add_argument("--lr_steps", type=int, default=0, help="学習率の cosine の終わり（再開時は元の値を渡す）")


class DepthSamples(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        d = D.load(self.names[i])
        m = D.target_mask(d)
        return (torch.from_numpy(d["src"]), torch.from_numpy(d["stu"]), torch.from_numpy(d["tea"]),
                torch.from_numpy(d["depth"]), torch.from_numpy(m))


def augment(src, stu, tea, dep, m):
    B = src.shape[0]
    use_tea = (torch.rand(B, 1, 1, 1, device=src.device) < 0.3)
    al = torch.where(use_tea, tea, stu)
    r = random.random()
    if r < 0.25:
        al = F.max_pool2d(al, 3, 1, 1)
    elif r < 0.5:
        al = -F.max_pool2d(-al, 3, 1, 1)
    if random.random() < 0.5:
        k = random.choice([3, 5])
        al = F.avg_pool2d(al, k, 1, k // 2, count_include_pad=False)
    x = torch.cat([src, al], 1)
    if random.random() < 0.5:
        x, dep, m = x.flip(-1), dep.flip(-1), m.flip(-1)
    return x, dep, m


def loss_fn(pred, dep, m):
    mf = m.float()
    l1 = (torch.abs(pred - dep) * mf).sum() / mf.sum().clamp(min=1)
    gx = lambda t: t[..., :, 1:] - t[..., :, :-1]
    gy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    mx = mf[..., :, 1:] * mf[..., :, :-1]; my = mf[..., 1:, :] * mf[..., :-1, :]
    g = ((torch.abs(gx(pred) - gx(dep)) * mx).sum() + (torch.abs(gy(pred) - gy(dep)) * my).sum()) / (mx.sum() + my.sum()).clamp(min=1)
    return l1 + 0.5 * g, {"l1": l1.item(), "grad": g.item()}


@torch.no_grad()
def evaluate(model):
    model.eval(); maes = []; ok = tot = 0
    for n in val_names:
        d = D.load(n)
        x = torch.from_numpy(D.model_input(d))[None].to(dev)
        p = model(x)[0].float().cpu().numpy()
        r = D.metrics(p, d)
        if r:
            maes.append(r["mae"]); ok += r["order_ok"]; tot += r["order_n"]
    model.train()
    if not maes:
        raise ValueError("No matching validation pixels for depth")
    return float(np.mean(maes)), ok / max(tot, 1)



def main():
    global a, dev, val_names
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"

    train, val = split(a.split)
    train_names = [a.data / (name + ".npz") for name in train]
    val_names = [a.data / (name + ".npz") for name in val[1::2]]
    if not val_names or a.batch < 1 or len(train_names) < a.batch:
        ap.error("Need two validation files and at least one full training batch")
    med, _ = D.baselines(train_names)
    print(f"train {len(train_names)}, validation A {len(val_names)}, device {dev}", flush=True)

    logit = np.log(np.clip(med, 1e-3, 1 - 1e-3) / (1 - np.clip(med, 1e-3, 1 - 1e-3)))
    model = PartDepthNet(init_logit=logit, student_path=a.student).to(dev)
    if a.resume:
        model.load_state_dict(torch.load(a.resume, map_location="cpu", weights_only=True))
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    dl = DataLoader(DepthSamples(train_names), batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.workers,
                    persistent_workers=a.workers > 0)
    mae0, ord0 = evaluate(model)
    print(f"step {a.start_step} ({'resumed' if a.resume else '= baseline a'}): A mae {mae0:.2f} order {ord0:.4f}", flush=True)
    log = open(f"{a.out}/metrics.jsonl", "a")
    prev = [json.loads(l)["A_mae"] for l in open(f"{a.out}/metrics.jsonl")][1:] if a.resume and os.path.exists(f"{a.out}/metrics.jsonl") else []
    log.write(json.dumps({"step": a.start_step, "A_mae": mae0, "A_order": ord0, **({"resumed": True} if a.resume else {})}) + "\n"); log.flush()
    t0 = time.time(); step = a.start_step; best = min(prev + [mae0]) if a.resume else 1e9; budget = a.minutes * 60
    lr_steps = a.lr_steps or None
    done = False
    while not done:
        for src, stu, tea, dep, m in dl:
            src, stu, tea = (t.to(dev).float() / 255 for t in (src, stu, tea))
            dep = dep.to(dev).float() / 255; m = m.to(dev)
            x, dep, m = augment(src, stu, tea, dep, m)
            el = time.time() - t0
            if step == 20 and not a.lr_steps:                         # 速度を測ってから学習率の終わりを決める
                lr_steps = int(budget / (el / 20))
                print(f"{el / 20:.2f} s/step -> about {lr_steps} steps in {a.minutes} min", flush=True)
            frac = min(1.0, step / lr_steps) if lr_steps else 0.0
            for g in opt.param_groups:
                g["lr"] = a.lr * (min(1.0, step / 100)) * 0.5 * (1 + math.cos(math.pi * frac))
            pred = model(x)
            loss, parts = loss_fn(pred, dep, m)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            step += 1
            if step % 50 == 0:
                print(f"step {step} {el / 60:.1f} min loss {loss.item():.4f} {parts}", flush=True)
            stop = el > budget or (a.max_steps and step >= a.max_steps)
            if step % a.eval_every == 0 or stop:
                mae, order = evaluate(model)
                rec = {"step": step, "min": round(el / 60, 1), "A_mae": mae, "A_order": order, **parts}
                log.write(json.dumps(rec) + "\n"); log.flush()
                print("eval", rec, flush=True)
                torch.save(model.state_dict(), f"{a.out}/last.pt")
                if mae < best:
                    best = mae; torch.save(model.state_dict(), f"{a.out}/best.pt")
            if stop:
                done = True
                break
    print("done", step, "steps, best A mae", best, flush=True)


if __name__ == "__main__":
    main()
