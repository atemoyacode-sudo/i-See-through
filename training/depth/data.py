"""Depth targets, baseline initialization, and evaluation metrics."""
import numpy as np

from .model import TAGS, DEPTH_TAGS

DI = [TAGS.index(t) for t in DEPTH_TAGS]      # 深度の部位 → 24 部位の番号


def load(path):
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def target_mask(d):
    """(23,H,W) bool: 教師の alpha > 0.5 で深度がある画素。"""
    return (d["tea"][DI] > 127) & (d["dmask"][:, None, None] > 0)


def baselines(train_names):
    """Recompute from this split so different data with the same count never reuse a cache."""
    vals = [[] for _ in DEPTH_TAGS]
    s = np.zeros((len(DEPTH_TAGS), 384, 192), np.float64); c = np.zeros_like(s)
    for n in train_names:
        d = load(n); m = target_mask(d); dep = d["depth"].astype(np.float64) / 255
        for k in range(len(DEPTH_TAGS)):
            if m[k].any():
                vals[k].append(np.median(dep[k][m[k]]))
        s += dep * m; c += m
    med = np.array([np.median(v) if v else 0.5 for v in vals], np.float32)
    mean_map = np.where(c >= 3, s / np.maximum(c, 1), med[:, None, None]).astype(np.float32)
    return med, mean_map


def metrics(pred, d):
    """pred (23,H,W) 0..1。入力は生徒の alpha なので、評価する画素は 教師 alpha > 0.5 かつ 生徒 alpha > 0.5。"""
    tgt = d["depth"].astype(np.float32) / 255
    m = target_mask(d) & (d["stu"][DI] > 127)
    n = int(m.sum())
    if n == 0:
        return None
    err = np.abs(pred - tgt)
    mae = float(err[m].mean() * 255)
    # 部位の中の起伏: 部位ごとに平均を引いてから
    rel = []
    for k in range(len(DEPTH_TAGS)):
        if m[k].sum() >= 16:
            p, t = pred[k][m[k]], tgt[k][m[k]]
            rel.append((np.abs((p - p.mean()) - (t - t.mean())).mean(), m[k].sum()))
    relief = float(sum(e * w for e, w in rel) / sum(w for _, w in rel) * 255) if rel else None
    # 前後の正解率: 同じ画素に 2 部位
    ok = tot = 0
    ks = [k for k in range(len(DEPTH_TAGS)) if m[k].any()]
    for i, a in enumerate(ks):
        for b in ks[i + 1:]:
            both = m[a] & m[b]
            if not both.any():
                continue
            td = tgt[a][both] - tgt[b][both]
            sel = np.abs(td) >= 8 / 255
            if not sel.any():
                continue
            pdif = pred[a][both][sel] - pred[b][both][sel]
            ok += int((np.sign(pdif) == np.sign(td[sel])).sum()); tot += int(sel.sum())
    return {"mae": mae, "relief": relief, "order_ok": ok, "order_n": tot, "pixels": n}


def model_input(d, alpha="stu"):
    """→ (28,384,192) float32: 元の絵 RGBA + 24 部位の alpha。"""
    return np.concatenate([d["src"], d[alpha]], 0).astype(np.float32) / 255
