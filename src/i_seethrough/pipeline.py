"""i-See-through の推論パイプライン。

モデルの場所は呼び出し側が渡す。
3段構成:

1. 体（384×192）と頭（192×192）の生徒 ONNX → 粗い 24 部位の RGBA
2. Refiner ONNX（256×256 タイル）→ 隠れた所の色と alpha の補正
3. 深度 ONNX（384×192）→ 部位ごとの深度（0 = 手前）

入力は RGBA の numpy 配列。完全に透明な入力は EmptyInputError で止める。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

BODY_TAGS = ["front hair", "back hair", "head", "neck", "neckwear", "topwear", "handwear",
             "bottomwear", "legwear", "footwear", "tail", "wings", "objects"]
HEAD_TAGS = ["headwear", "face", "irides", "eyebrow", "eyewhite", "eyelash", "eyewear", "ears",
             "earwear", "nose", "mouth"]
TAGS = BODY_TAGS + HEAD_TAGS
FACTOR = 4.0


class SeparationError(RuntimeError):
    """CLI が利用者に見せるエラー。"""


class EmptyInputError(SeparationError):
    """入力が空、または完全に透明。"""


class ModelError(SeparationError):
    """モデルが無い・読めない・ハッシュが違う。"""


@dataclass
class ModelSet:
    body: str
    head: str
    refiner: Optional[str] = None
    depth: Optional[str] = None


@dataclass
class Sessions:
    body: object
    head: object
    refiner: object = None
    depth: object = None


@dataclass
class Result:
    layers: np.ndarray                      # (24, 4, H, W) float32, TAGS の順
    depth: Optional[np.ndarray] = None      # (23, H, W) float32, 'head' 以外の順
    head_box: Optional[List[int]] = None
    times: Dict[str, float] = field(default_factory=dict)
    refiner_tiles: int = 0
    canvas: Tuple[int, int] = (0, 0)


def st_rect_canvas(img: np.ndarray, resolution: int = 1024) -> np.ndarray:
    """See-through の ST_RECT=1 と同じキャンバス（人物の枠 + 2%、長辺 1024、64 の倍数）。

    img は (H, W, 4) の uint8。完全に透明なら EmptyInputError。
    """
    if img.ndim != 3 or img.shape[2] != 4:
        raise EmptyInputError("入力は RGBA である必要があります")
    if img.dtype != np.uint8:
        raise EmptyInputError("入力は uint8 の RGBA である必要があります")
    a = img[..., 3]
    if not np.any(a > 0):
        raise EmptyInputError(
            "入力画像が完全に透明です（alpha がすべて 0）。"
            "背景を切り抜いた PNG を使う場合は、人物が残っているか確認してください。"
        )
    ys, xs = np.nonzero(a > 0)
    m = int(0.02 * max(img.shape[:2]))
    x0, y0 = max(xs.min() - m, 0), max(ys.min() - m, 0)
    x1, y1 = min(xs.max() + 1 + m, img.shape[1]), min(ys.max() + 1 + m, img.shape[0])
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    scale = max(ch, cw) / resolution
    H = int(np.ceil(ch / scale / 64) * 64)
    W = int(np.ceil(cw / scale / 64) * 64)
    ph, pw = int(round(H * scale)), int(round(W * scale))
    padx, pady = (pw - cw) // 2, (ph - ch) // 2
    if ph * pw > 40_000_000:
        raise EmptyInputError("入力画像の縦横比が極端です。")
    padded = np.zeros((ph, pw, 4), dtype=img.dtype)
    padded[pady:pady + ch, padx:padx + cw] = crop
    return np.asarray(Image.fromarray(padded).resize((W, H), Image.LANCZOS if scale > 1 else Image.BILINEAR))


def load_image(path) -> np.ndarray:
    """Read a still image from a file or a binary stream."""
    try:
        with Image.open(path) as im:
            if im.width * im.height > 20_000_000 or getattr(im, "is_animated", False):
                raise EmptyInputError("2,000 万画素以内の静止画を指定してください。")
            return np.asarray(ImageOps.exif_transpose(im).convert("RGBA"))
    except (OSError, Image.DecompressionBombError) as e:
        raise EmptyInputError(f"画像を読めません: {e}") from e


def letterbox(img_hw4: np.ndarray, H: int, W: int):
    h, w = img_hw4.shape[:2]
    s = min(H / h, W / w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    frame = np.zeros((H, W, 4), np.uint8)
    frame[oy:oy + nh, ox:ox + nw] = np.asarray(Image.fromarray(img_hw4).resize((nw, nh), Image.LANCZOS))
    return frame, s, ox, oy, nw, nh


def crop_head_rule(iw, ih, x, y, w, h):
    x1, y1, x2, y2 = x, y, x + w, y + h
    if w < iw // 2:
        px = min(iw - x - w, x, w // 5)
        x1, x2 = min(max(x - px, 0), iw), min(max(x + w + px, 0), iw)
    if h < ih // 2:
        py = min(ih - y - h, y, h // 5)
        y1, y2 = min(max(y - py, 0), ih), min(max(y + h + py, 0), ih)
    return x1, y1, x2, y2


def resize_layers(lay: np.ndarray, W: int, H: int) -> np.ndarray:
    """(K, 4, h, w) float → (K, 4, H, W)。straight RGBA を premultiplied で拡大して戻す。"""
    out = np.empty((lay.shape[0], 4, H, W), np.float32)
    for k in range(lay.shape[0]):
        a = lay[k, 3]
        pre = np.concatenate([lay[k, :3] * a[None], a[None]], 0)
        up = np.stack([np.asarray(Image.fromarray(c.astype(np.float32), "F").resize((W, H), Image.BILINEAR)) for c in pre])
        al = np.clip(up[3], 0, 1)
        rgb = np.where(al[None] > 1e-3, up[:3] / np.maximum(al[None], 1e-3), up[:3])
        out[k, :3], out[k, 3] = np.clip(rgb, 0, 1), al
    return out


def to_factor(lay: np.ndarray, factor: float) -> np.ndarray:
    """(K,4,H,W) → premultiplied で H/factor に面積平均 → straight に戻して元の大きさへ双一次で拡大。"""
    K, _, H, W = lay.shape
    h, w = max(1, int(round(H / factor))), max(1, int(round(W / factor)))
    small = np.empty((K, 4, h, w), np.float32)
    for k in range(K):
        a = lay[k, 3]
        pre = np.concatenate([lay[k, :3] * a[None], a[None]], 0)
        small[k] = np.stack([np.asarray(Image.fromarray(c.astype(np.float32), "F").resize((w, h), Image.BOX)) for c in pre])
        al = np.clip(small[k, 3], 0, 1)
        small[k, :3] = np.where(al[None] > 1e-3, small[k, :3] / np.maximum(al[None], 1e-3), small[k, :3])
        small[k, 3] = al
    out = np.empty_like(lay)
    for k in range(K):
        out[k] = np.stack([np.asarray(Image.fromarray(c, "F").resize((W, H), Image.BILINEAR)) for c in small[k]])
    return np.clip(out, 0, 1)


def _feather(tile: int, overlap: int, top: bool, bot: bool, left: bool, right: bool) -> np.ndarray:
    wy = np.ones(tile, np.float32)
    wx = np.ones(tile, np.float32)
    ramp = np.linspace(0.0, 1.0, overlap + 2, dtype=np.float32)[1:-1]
    if not top:
        wy[:overlap] = ramp
    if not bot:
        wy[-overlap:] = ramp[::-1]
    if not left:
        wx[:overlap] = ramp
    if not right:
        wx[-overlap:] = ramp[::-1]
    return wy[:, None] * wx[None, :]


def _positions(length: int, tile: int, overlap: int) -> List[int]:
    if length <= tile:
        return [0]
    pos = list(range(0, length - tile, tile - overlap))
    if not pos or pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


def refine_layer(sess, src, coarse, omax, suma, factor, tile=256, overlap=32, cull=0.005):
    """Refiner の 1 部位ぶん。端の複製パディング、台形の重み、空のタイルは飛ばす。"""
    _, H, W = src.shape
    ph, pw = max(0, tile - H), max(0, tile - W)
    pad = (lambda a: np.pad(a, ((0, 0), (0, ph), (0, pw)), mode="edge")) if (ph or pw) else (lambda a: a)
    src, coarse, omax, suma = pad(src), pad(coarse), pad(omax), pad(suma)
    Hp, Wp = H + ph, W + pw
    ys = (((np.arange(Hp, dtype=np.float32) + 0.5) / factor) % 1.0) * 2.0 - 1.0
    xs = (((np.arange(Wp, dtype=np.float32) + 0.5) / factor) % 1.0) * 2.0 - 1.0
    yp, xp = _positions(Hp, tile, overlap), _positions(Wp, tile, overlap)
    acc = np.zeros((4, Hp, Wp), np.float32)
    wgt = np.zeros((1, Hp, Wp), np.float32)
    buf = np.empty((1, 12, tile, tile), np.float32)
    run = 0
    for yi, y0 in enumerate(yp):
        for xi, x0 in enumerate(xp):
            y1, x1 = y0 + tile, x0 + tile
            fw = _feather(tile, overlap, yi == 0, yi == len(yp) - 1, xi == 0, xi == len(xp) - 1)
            wgt[0, y0:y1, x0:x1] += fw
            c = coarse[:, y0:y1, x0:x1]
            if float(c[3].max()) < cull:
                continue
            buf[0, 0:4] = src[:, y0:y1, x0:x1]
            buf[0, 4:8] = c
            buf[0, 8:9] = omax[:, y0:y1, x0:x1]
            buf[0, 9:10] = suma[:, y0:y1, x0:x1]
            buf[0, 10] = ys[y0:y1, None]
            buf[0, 11] = xs[None, x0:x1]
            acc[:, y0:y1, x0:x1] += sess.run(None, {"tile_in": buf})[0][0] * fw[None]
            run += 1
    return acc[:, :H, :W] / np.maximum(wgt[:, :H, :W], 1e-6), run


def _session(path: str, threads: int, label: str):
    import onnxruntime as ort
    ort.disable_telemetry_events()
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(threads))
    try:
        return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001
        raise ModelError(f"{label} のモデルを読めません（{type(e).__name__}: {e}）: {path}") from e


def load_sessions(models: ModelSet, use_refiner: bool = True, use_depth: bool = True,
                  threads: int = 4) -> Sessions:
    """ONNX を読む。足りないモデルは、どれが無いか名指しして ModelError。"""
    missing = []
    for role in ("body", "head"):
        p = getattr(models, role)
        if not p:
            missing.append(role)
    if use_refiner and not models.refiner:
        missing.append("refiner")
    if use_depth and not models.depth:
        missing.append("depth")
    if missing:
        raise ModelError(
            "モデルが足りません: " + ", ".join(missing)
            + "。--models-dir に公開モデル一式を置くか、"
              "--body/--head/--refiner/--depth で ONNX を指定してください。"
        )
    import os
    for role in ("body", "head", "refiner", "depth"):
        p = getattr(models, role)
        if p and not os.path.isfile(p):
            raise ModelError(f"{role} のモデルがありません: {p}")
    return Sessions(
        body=_session(models.body, threads, "body"),
        head=_session(models.head, threads, "head"),
        refiner=_session(models.refiner, threads, "refiner") if use_refiner else None,
        depth=_session(models.depth, threads, "depth") if use_depth else None,
    )


def stage1(canvas: np.ndarray, body, head, times: Optional[dict] = None):
    """1段目: キャンバス（RGBA uint8）→ 粗い層 (24, 4, H, W) と頭の枠。"""
    times = {} if times is None else times
    H, W = canvas.shape[:2]
    t = time.perf_counter()
    frame, s, ox, oy, nw, nh = letterbox(canvas, 384, 192)
    b = body.run(None, {"src": (frame.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0][0]
    times["body_ms"] = round(1000 * (time.perf_counter() - t), 1)
    body_c = resize_layers(b[:, :, oy:oy + nh, ox:ox + nw], W, H)

    t = time.perf_counter()
    ha = b[2, 3, oy:oy + nh, ox:ox + nw] > 15 / 255
    head_c = np.zeros((len(HEAD_TAGS), 4, H, W), np.float32)
    head_box = None
    if ha.sum() >= 4:
        ys_, xs_ = np.nonzero(ha)
        x = int(xs_.min() / s)
        y = int(ys_.min() / s)
        w = int((xs_.max() + 1 - xs_.min()) / s)
        h = int((ys_.max() + 1 - ys_.min()) / s)
        x1, y1, x2, y2 = crop_head_rule(W, H, x, y, w, h)
        crop = canvas[y1:y2, x1:x2]
        ch_, cw_ = crop.shape[:2]
        sz = max(ch_, cw_)
        sq = np.zeros((sz, sz, 4), np.uint8)
        py0, px0 = (sz - ch_) // 2, (sz - cw_) // 2
        sq[py0:py0 + ch_, px0:px0 + cw_] = crop
        hin = np.asarray(Image.fromarray(sq).resize((192, 192), Image.LANCZOS)).astype(np.float32) / 255
        hl = head.run(None, {"src": hin.transpose(2, 0, 1)[None]})[0][0]
        up = resize_layers(hl, sz, sz)[:, :, py0:py0 + ch_, px0:px0 + cw_]
        head_c[:, :, y1:y2, x1:x2] = up
        head_box = [int(x1), int(y1), int(x2), int(y2)]
    times["head_ms"] = round(1000 * (time.perf_counter() - t), 1)
    return np.concatenate([body_c, head_c], 0), head_box


def stage2_inputs(coarse: np.ndarray, factor: float = FACTOR):
    """2段目へ入れる粗い層（1/4 の面積平均）と、部位ごとの「他の部位の最大 alpha」・alpha の和。

    体の段の 'head' は頭の段と重なるので、最大 alpha・和からは外す。
    """
    coarse = to_factor(coarse, factor)
    use = [i for i, tg in enumerate(TAGS) if tg != "head"]
    al = coarse[use, 3]
    suma = al.sum(0, keepdims=True)
    order = np.argsort(-al, axis=0)
    top1 = np.take_along_axis(al, order[:1], 0)[0]
    top2 = np.take_along_axis(al, order[1:2], 0)[0]
    omax = [(np.where(np.isclose(top1, coarse[k, 3]), top2, top1) if tg != "head" else top1)[None]
            for k, tg in enumerate(TAGS)]
    return coarse, omax, suma


def stage2(ref, src, coarse, factor: float = FACTOR):
    coarse, omax, suma = stage2_inputs(coarse, factor)
    fine = np.empty_like(coarse)
    tiles = 0
    for k in range(len(TAGS)):
        if coarse[k, 3].max() < 0.005:
            fine[k] = coarse[k]
            continue
        fine[k], n = refine_layer(ref, src, coarse[k], omax[k], suma, factor)
        tiles += n
    return fine, tiles


def visible_weights(alpha: np.ndarray, src_alpha: np.ndarray) -> np.ndarray:
    """描く順（layers.DRAW_ORDER、'head' を除く）で、手前の部位を透けてその部位まで届く割合 × 元の絵の不透明さ。"""
    from .layers import DRAW_ORDER
    sa = np.clip((src_alpha - 0.3) / 0.4, 0, 1)
    trans = np.ones(src_alpha.shape, np.float32)
    w = np.zeros_like(alpha)
    for tg in reversed(DRAW_ORDER):
        if tg == "head" or tg not in TAGS:
            continue
        if tg == "face":
            w[TAGS.index("head")] = trans * sa
        k = TAGS.index(tg)
        w[k] = trans * sa
        trans = trans * (1 - alpha[k])
    return w


def source_rgb(fine: np.ndarray, src: np.ndarray) -> np.ndarray:
    """見えている色は元の絵から取る: 色 = w·元の絵 + (1−w)·予測。隠れた所の色は予測のまま。"""
    w = visible_weights(fine[:, 3], src[3])[:, None]
    out = fine.copy()
    out[:, :3] = w * src[None, :3] + (1 - w) * fine[:, :3]
    return out


def stage3(sess, canvas: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """3段目: キャンバス RGBA uint8 と 1段目の alpha (24,H,W) → 深度 (23,H,W)（'head' 以外、0 = 手前）。"""
    H, W = canvas.shape[:2]
    frame, s, ox, oy, nw, nh = letterbox(canvas, 384, 192)
    a = np.zeros((len(TAGS), 384, 192), np.float32)
    for k in range(len(TAGS)):
        a[k, oy:oy + nh, ox:ox + nw] = np.asarray(
            Image.fromarray(alpha[k].astype(np.float32), "F").resize((nw, nh), Image.BOX))
    x = np.concatenate([frame.astype(np.float32).transpose(2, 0, 1) / 255, a], 0)[None]
    dep = sess.run(None, {"x": x})[0][0]
    return np.stack([np.asarray(Image.fromarray(c[oy:oy + nh, ox:ox + nw], "F").resize((W, H), Image.BILINEAR))
                     for c in dep])


def run(canvas: np.ndarray, sessions: Sessions, use_refiner: bool = True,
        use_source_rgb: bool = True, use_depth: bool = True) -> Result:
    """キャンバス → 部位の RGBA と深度。times に段ごとのミリ秒を入れて返す。"""
    t_all = time.perf_counter()
    times: Dict[str, float] = {}
    H, W = canvas.shape[:2]
    coarse, head_box = stage1(canvas, sessions.body, sessions.head, times)
    src = canvas.astype(np.float32).transpose(2, 0, 1) / 255
    fine = coarse
    tiles = 0
    if use_refiner and sessions.refiner is not None:
        t = time.perf_counter()
        fine, tiles = stage2(sessions.refiner, src, coarse)
        times["refiner_ms"] = round(1000 * (time.perf_counter() - t), 1)
        times["refiner_tiles"] = tiles
    if use_source_rgb:
        fine = source_rgb(fine, src)
    depth = None
    if use_depth and sessions.depth is not None:
        t = time.perf_counter()
        depth = stage3(sessions.depth, canvas, coarse[:, 3])
        times["depth_ms"] = round(1000 * (time.perf_counter() - t), 1)
    times["total_s"] = round(time.perf_counter() - t_all, 2)
    return Result(layers=fine, depth=depth, head_box=head_box, times=times,
                  refiner_tiles=tiles, canvas=(W, H))
