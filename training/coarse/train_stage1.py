"""Train the body or head student, select by mask overlap and export to ONNX."""
import argparse
import glob
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .student_model import BODY_TAGS, HEAD_TAGS, RigSafetyLoss, make_body_student, make_head_student

class Samples(Dataset):
    def __init__(self, paths, augment, which):
        self.keys = ("body_src", "body_layers") if which == "body" else ("head_src", "head_layers")
        self.paths, self.augment = paths, augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with np.load(self.paths[i]) as d:
            src = torch.from_numpy(d[self.keys[0]]).float() / 255.0
            lay = torch.from_numpy(d[self.keys[1]]).float() / 255.0
        if self.augment and random.random() < 0.5:           # left-right flip; no tag is side-specific
            src, lay = src.flip(-1), lay.flip(-1)
        if self.augment == "strong":
            src, lay = strong_aug(src, lay)
        return src, lay


def strong_aug(src, lay):
    """Same geometric and color change on the source and every teacher layer, so the targets stay exact:
    scale 0.85-1.15, shift up to 8% per axis, rotation up to 10 degrees (outside -> transparent), then a hue
    rotation in YIQ space with brightness/contrast/saturation jitter applied to RGB only (alpha untouched)."""
    K = lay.shape[0]
    x = torch.cat([src[None], lay], 0)                          # (1+K, 4, H, W)
    s_ = random.uniform(0.85, 1.15); r = math.radians(random.uniform(-10, 10))
    tx, ty = random.uniform(-0.08, 0.08) * 2, random.uniform(-0.08, 0.08) * 2
    ar = x.shape[-2] / x.shape[-1]                              # H/W: rotate in pixels, not in the stretched [-1,1] square
    th = torch.tensor([[math.cos(r) / s_, -math.sin(r) / s_ * ar, tx], [math.sin(r) / s_ / ar, math.cos(r) / s_, ty]],
                      dtype=x.dtype)
    grid = F.affine_grid(th[None].expand(x.shape[0], 2, 3), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    h = math.radians(random.uniform(-180, 180)) if random.random() < 0.5 else 0.0
    c, sn = math.cos(h), math.sin(h)
    to_yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]])
    sat = random.uniform(0.7, 1.3)
    rot = torch.tensor([[1, 0, 0], [0, c * sat, -sn * sat], [0, sn * sat, c * sat]])
    m = torch.linalg.inv(to_yiq) @ rot @ to_yiq
    con, bri = random.uniform(0.8, 1.2), random.uniform(-0.08, 0.08)
    rgb = torch.einsum("ij,njhw->nihw", m, x[:, :3])
    rgb = ((rgb - 0.5) * con + 0.5 + bri).clamp(0, 1)
    x = torch.cat([rgb, x[:, 3:4]], 1)
    return x[0], x[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--which", choices=["body", "head"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (smoke test)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--aug", choices=["flip", "strong"], default="flip",
                    help="strong: flip + the same random scale/shift/rotation and hue/brightness/contrast on source and layers")
    ap.add_argument("--wd", type=float, default=0.01, help="AdamW weight decay")
    ap.add_argument("--balance", action="store_true", help="sample pictures with rare parts more often (per-tag 1/sqrt(freq))")
    ap.add_argument("--val_split", default="", help="split.json of an earlier run: hold out exactly its val pictures")
    ap.add_argument("--alpha_loss", choices=["l1", "bce_dice"], default="bce_dice")
    a = ap.parse_args()

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    amp = dev == "cuda" and torch.cuda.is_bf16_supported()
    os.makedirs(a.out, exist_ok=True)
    LAY = f"{a.which}_layers"
    TAGS = BODY_TAGS if a.which == "body" else HEAD_TAGS

    files = sorted(glob.glob(os.path.join(a.data, "*.npz")))
    if len(files) < 2:
        raise SystemExit(f"need at least 2 samples in {a.data}, found {len(files)}")
    if a.val_split:
        keep = set(json.load(open(a.val_split))["val"])
        val_files = [f for f in files if os.path.basename(f) in keep]
        if len(val_files) != len(keep):
            raise SystemExit(f"--val_split names {len(keep)} val pictures, found {len(val_files)} in {a.data}")
        train_files = [f for f in files if os.path.basename(f) not in keep]
    else:
        order = files[:]
        random.Random(a.seed).shuffle(order)
        n_val = max(1, round(len(order) * a.val_frac))
        val_files, train_files = sorted(order[:n_val]), sorted(order[n_val:])
    if not train_files or not val_files:
        raise SystemExit("Need at least one training and one validation sample")
    json.dump({"train": [os.path.basename(f) for f in train_files], "val": [os.path.basename(f) for f in val_files]},
              open(os.path.join(a.out, "split.json"), "w"), indent=0)

    sampler = None
    if a.balance:
        present = np.stack([(np.load(f)[LAY][:, 3].reshape(len(TAGS), -1) > 127).sum(1) > 16 for f in train_files])
        freq = present.mean(0).clip(1e-3)
        w = np.maximum((present / np.sqrt(freq)).max(1), 1.0)       # a picture counts for its rarest present part
        print("balance: part frequency", {t: round(float(f), 3) for t, f in zip(TAGS, freq)},
              "weight min/median/max", round(float(w.min()), 2), round(float(np.median(w)), 2), round(float(w.max()), 2), flush=True)
        sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(train_files), replacement=True)
    train_dl = DataLoader(Samples(train_files, a.aug, a.which), batch_size=a.batch, shuffle=sampler is None, sampler=sampler,
                          num_workers=a.workers, drop_last=len(train_files) > a.batch, pin_memory=dev == "cuda", persistent_workers=a.workers > 0)
    val_dl = DataLoader(Samples(val_files, None, a.which), batch_size=a.batch, shuffle=False, num_workers=a.workers)

    model = (make_body_student() if a.which == "body" else make_head_student()).to(dev)
    rig_loss = RigSafetyLoss(is_head=a.which == "head")

    def loss_fn(pred, gt, src):
        total, parts = rig_loss(pred, gt, src)
        if a.alpha_loss == "bce_dice":
            pa, ga = pred[:, :, 3].clamp(1e-4, 1 - 1e-4), gt[:, :, 3]
            bce = F.binary_cross_entropy(pa, ga)
            inter = (pa * ga).sum(dim=(-2, -1))
            den = pa.sum(dim=(-2, -1)) + ga.sum(dim=(-2, -1))
            present = (ga.sum(dim=(-2, -1)) > 16).float()   # Dice only for parts present in the teacher layer
            dice = ((1 - (2 * inter + 1) / (den + 1)) * present).sum() / present.sum().clamp_min(1)
            total = total + 2.0 * bce + 1.0 * dice
            parts.update(bce=round(float(bce.item()), 4), dice=round(float(dice.item()), 4), total=round(float(total.item()), 4))
        return total, parts

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    # Preserve the original schedule, even when the loader drops its last partial batch.
    steps_per_epoch = max(1, math.ceil(len(train_files) / a.batch))
    total_steps = a.max_steps or a.epochs * steps_per_epoch
    # Avoid a zero-length warm-up segment in a 20-step pilot run.
    pct = 0.1 if total_steps == 20 else 0.05
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total_steps, pct_start=pct)
    start_epoch, step, best = 0, 0, -1.0
    if a.resume and os.path.exists(os.path.join(a.out, "last.pt")):
        ck = torch.load(os.path.join(a.out, "last.pt"), map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
    print(f"device {dev} amp_bf16 {amp} | {a.which}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params | "
          f"alpha_loss {a.alpha_loss} aug {a.aug} wd {a.wd} balance {a.balance} | train {len(train_files)} val {len(val_files)} | epochs {a.epochs} from {start_epoch} | steps {total_steps}", flush=True)

    @torch.no_grad()
    def evaluate():
        model.eval()
        inter = torch.zeros(len(TAGS)); union = torch.zeros(len(TAGS)); l1 = 0.0; n = 0; losses = []
        for src, lay in val_dl:
            src, lay = src.to(dev), lay.to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                pred = model(src)
            pred = pred.float()
            losses.append(loss_fn(pred, lay, src)[0].item())
            pa, ga = pred[:, :, 3] > 0.5, lay[:, :, 3] > 0.5
            inter += (pa & ga).sum(dim=(0, 2, 3)).cpu(); union += (pa | ga).sum(dim=(0, 2, 3)).cpu()
            l1 += (pred[:, :, 3] - lay[:, :, 3]).abs().mean().item() * src.shape[0]; n += src.shape[0]
        model.train()
        iou = {t: (round(float(inter[k] / union[k]), 4) if union[k] > 0 else None) for k, t in enumerate(TAGS)}
        weighted = float(inter.sum() / union.sum().clamp_min(1))
        return {"val_loss": round(float(np.mean(losses)), 4), "val_weighted_iou": round(weighted, 4),
                "val_alpha_l1": round(l1 / max(1, n), 4), "val_iou": iou}

    metrics = open(os.path.join(a.out, "metrics.jsonl"), "a")
    t0 = time.time()
    model.train()
    for epoch in range(start_epoch, a.epochs):
        running = []
        for src, lay in train_dl:
            # non_blocking only on CUDA (pinned memory); on MPS it can read the freed source
            # buffer and hand the model NaNs.
            nb = dev == "cuda"
            src, lay = src.to(dev, non_blocking=nb), lay.to(dev, non_blocking=nb)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                pred = model(src)
            loss, parts = loss_fn(pred.float(), lay, src)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            running.append(parts)
            if a.max_steps and step >= a.max_steps:
                break
        ev = evaluate()
        rec = {"epoch": epoch, "step": step, "seconds": round(time.time() - t0, 1), "lr": sched.get_last_lr()[0],
               "train": {k: round(float(np.mean([p[k] for p in running])), 4) for k in running[0]}, **ev}
        metrics.write(json.dumps(rec) + "\n"); metrics.flush()
        print(f"epoch {epoch} step {step} train {rec['train']['total']} | val loss {ev['val_loss']} "
              f"wIoU {ev['val_weighted_iou']} | {rec['seconds']}s", flush=True)
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "epoch": epoch, "step": step, "best": max(best, ev["val_weighted_iou"]), "which": a.which}
        torch.save(state, os.path.join(a.out, "last.pt"))
        if ev["val_weighted_iou"] > best:
            best = ev["val_weighted_iou"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": ev}, os.path.join(a.out, "best.pt"))
        if a.max_steps and step >= a.max_steps:
            break

    best_ck = torch.load(os.path.join(a.out, "best.pt"), map_location="cpu", weights_only=True)
    export = (make_body_student() if a.which == "body" else make_head_student()).eval()
    export.load_state_dict(best_ck["model"])
    hw = (384, 192) if a.which == "body" else (192, 192)
    onnx_path = os.path.join(a.out, f"{a.which}.onnx")
    torch.onnx.export(export, torch.zeros(1, 4, *hw), onnx_path, opset_version=17, input_names=["src"],
                      output_names=["layers"], dynamo=False)
    print(f"best epoch {best_ck['epoch']} wIoU {best_ck['val']['val_weighted_iou']} -> {onnx_path}", flush=True)


if __name__ == "__main__":
    main()
