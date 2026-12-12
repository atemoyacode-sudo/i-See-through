"""部位の RGBA → 一覧（layers.json）・重ねた絵・PSD・ZIP。

描く順は部位ごとに決めた順（奥 → 手前、DRAW_ORDER）。深度があるときは 2.5D 表示用の
<tag>_dz.png も作り、ZIP には layers.json が参照するファイルをすべて入れる
（以前は深度画像が ZIP に入らず、layers.json の参照先が欠けていた）。
"""
from __future__ import annotations

import io
import json
import os
import zipfile

import numpy as np
from PIL import Image, ImageFilter

# 奥 → 手前。体の 'head' は顔の部位と重なるので、最初は表示しない。
DRAW_ORDER = ["wings", "back hair", "tail", "legwear", "footwear", "bottomwear", "topwear", "neck",
              "neckwear", "handwear", "head", "ears", "earwear", "face", "nose", "mouth", "eyewhite",
              "irides", "eyelash", "eyebrow", "eyewear", "front hair", "headwear", "objects"]
HIDDEN_AT_START = {"head"}
LABELS = {"wings": "翼", "back hair": "後ろ髪", "tail": "しっぽ", "legwear": "脚", "footwear": "靴",
          "bottomwear": "下の服", "topwear": "上の服", "neck": "首", "neckwear": "首飾り", "handwear": "手・袖",
          "head": "頭（体の段）", "ears": "耳", "earwear": "耳飾り", "face": "顔", "nose": "鼻", "mouth": "口",
          "eyewhite": "白目", "irides": "黒目", "eyelash": "まつ毛", "eyebrow": "眉", "eyewear": "眼鏡",
          "front hair": "前髪", "headwear": "帽子・髪飾り", "objects": "持ち物"}
MIN_PIXELS = 30   # これより小さい（ほぼ空の）レイヤーは「空」として扱う


def save_layers(layer_dir: str, tags, layers: np.ndarray, depth_tags=None, depth: np.ndarray = None) -> None:
    """推論結果の (K,4,H,W) float を <tag>.png / <tag>_depth.png として書く。"""
    os.makedirs(layer_dir, exist_ok=True)
    for k, tag in enumerate(tags):
        rgba = np.concatenate([layers[k, :3], layers[k, 3:4]], 0).transpose(1, 2, 0)
        Image.fromarray(np.clip(rgba * 255 + 0.5, 0, 255).astype(np.uint8), "RGBA").save(
            os.path.join(layer_dir, f"{tag}.png"))
    if depth is not None and depth_tags is not None:
        for k, tag in enumerate(depth_tags):
            Image.fromarray(np.clip(depth[k] * 255 + 0.5, 0, 255).astype(np.uint8), "L").save(
                os.path.join(layer_dir, f"{tag}_depth.png"))


def collect(layer_dir: str) -> dict:
    """layer_dir から、描く順のレイヤー情報を返す。"""
    src_path = os.path.join(layer_dir, "src_img.png")
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"src_img.png がありません: {src_path}")
    src = Image.open(src_path).convert("RGBA")
    W, H = src.size
    layers = []
    for tag in DRAW_ORDER:
        p = os.path.join(layer_dir, f"{tag}.png")
        if not os.path.isfile(p):
            continue
        im = Image.open(p).convert("RGBA")
        if im.size != (W, H):
            continue
        a = np.asarray(im)[..., 3]
        n = int((a > 127).sum())
        bbox = im.getchannel("A").getbbox()
        layers.append({"tag": tag, "label": LABELS.get(tag, tag), "file": f"{tag}.png", "pixels": n,
                       "bbox": bbox, "empty": n < MIN_PIXELS, "visible": n >= MIN_PIXELS and tag not in HIDDEN_AT_START})
    return {"schema_version": 1, "width": W, "height": H, "layers": layers,
            "stack_order": "back_to_front", "source": "src_img.png", "composite": "composite.png"}


def _blur_filled(filled: np.ndarray, sigma: float) -> np.ndarray:
    # Pillow GaussianBlur supports 8-bit grayscale on all supported platforms.
    image = Image.fromarray(np.clip(filled + 0.5, 0, 255).astype(np.uint8))
    return np.asarray(image.filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float32)


def add_depth(layer_dir: str, info: dict) -> bool:
    """<tag>_depth.png（0=手前・255=奥）があれば、2.5D 表示用に <tag>_dz.png を作る。

    部位の外（alpha<=127）はその部位の中央値で埋め、5px ぼかして縁で絵が引っぱられないようにする。
    """
    found = False
    for L in info["layers"]:
        p = os.path.join(layer_dir, f"{L['tag']}_depth.png")
        if L["empty"] or not os.path.isfile(p):
            continue
        d = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
        a = np.asarray(Image.open(os.path.join(layer_dir, L["file"])).convert("RGBA"))[..., 3] > 127
        if d.shape != a.shape or a.sum() == 0:
            continue
        med = float(np.median(d[a]))
        filled = np.where(a, d, med)
        filled = _blur_filled(filled, 5)
        Image.fromarray(np.clip(filled + 0.5, 0, 255).astype(np.uint8), "L").save(
            os.path.join(layer_dir, f"{L['tag']}_dz.png"))
        L["raw_depth_file"] = f"{L['tag']}_depth.png"
        L["depth_file"] = f"{L['tag']}_dz.png"
        L["depth_median"] = round(med / 255, 4)
        found = True
    info["depth"] = found
    return found


def composite(layer_dir: str, info: dict, only_visible: bool = True) -> Image.Image:
    W, H = info["width"], info["height"]
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for L in info["layers"]:
        if only_visible and not L["visible"]:
            continue
        out.alpha_composite(Image.open(os.path.join(layer_dir, L["file"])).convert("RGBA"))
    return out


def thumb(img: Image.Image, path: str, size: int = 256) -> None:
    th = img.copy()
    th.thumbnail((size, size))
    bg = Image.new("RGB", th.size, (246, 246, 244))
    bg.paste(th, mask=th.split()[3])
    bg.save(path, quality=85)


def write_psd(layer_dir: str, info: dict, path: str) -> None:
    try:
        from psd_tools import PSDImage
        from psd_tools.api.layers import PixelLayer
    except ImportError as e:
        raise RuntimeError("PSD を書くには psd-tools が必要です（pip install psd-tools）") from e
    W, H = info["width"], info["height"]
    psd = PSDImage.new("RGBA", (W, H))
    for L in info["layers"]:               # PSD は先に入れたものが奥
        if L["empty"] or not L["bbox"]:
            continue
        x0, y0, x1, y1 = L["bbox"]
        im = Image.open(os.path.join(layer_dir, L["file"])).convert("RGBA").crop((x0, y0, x1, y1))
        layer = PixelLayer.frompil(im, psd, name=L["tag"], top=y0, left=x0)
        layer.visible = L["visible"]
    src = Image.open(os.path.join(layer_dir, "src_img.png")).convert("RGBA")
    ref = PixelLayer.frompil(src, psd, name="source")
    ref.visible = False
    psd.save(path)


def _zip_members(layer_dir: str, info: dict):
    """ZIP に入れる (実ファイル, ZIP 内の名前)。layers.json が参照するものは必ず入れる。"""
    seen = set()
    for L in info["layers"]:
        names = [L["file"]]
        if L.get("depth_file"):
            names.append(L["depth_file"])
        # 深度の生ファイル（<tag>_depth.png）も、あれば一緒に入れる
        raw_depth = f"{L['tag']}_depth.png"
        if os.path.isfile(os.path.join(layer_dir, raw_depth)):
            names.append(raw_depth)
        for name in names:
            if name in seen:
                continue
            p = os.path.join(layer_dir, name)
            seen.add(name)
            yield p, f"layers/{name}"
    yield os.path.join(layer_dir, "src_img.png"), "src_img.png"


def write_zip(layer_dir: str, info: dict, path: str, merged=None) -> None:
    with zipfile.ZipFile(path + ".tmp", "w", zipfile.ZIP_STORED) as z:
        buffer = io.BytesIO()
        if merged is None:
            merged = composite(layer_dir, info)
        merged.save(buffer, format="PNG")
        z.writestr("composite.png", buffer.getvalue())
        for src, arc in _zip_members(layer_dir, info):
            z.write(src, arc)
        z.writestr("layers.json", json.dumps(info, ensure_ascii=False, indent=1))
    os.replace(path + ".tmp", path)


def verify_zip(path: str) -> dict:
    """ZIP を開いて、layers.json が参照するファイルがすべて入っているか確かめる。"""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        info = json.loads(z.read("layers.json"))
        missing = []
        for L in info.get("layers", []):
            for key in ("file", "depth_file", "raw_depth_file"):
                f = L.get(key)
                if f and f"layers/{f}" not in names:
                    missing.append(f"layers/{f}")
        for name in ("src_img.png", "composite.png"):
            if name not in names:
                missing.append(name)
    return {"ok": not missing, "missing": missing, "files": len(names)}


def finish(layer_dir: str, out_dir: str, make_thumb: bool = True, make_psd: bool = True,
           make_zip: bool = True) -> dict:
    """分解が終わったあと: out_dir に layers.json・composite.png・（thumb.jpg）・layers.psd・layers.zip を作る。"""
    os.makedirs(out_dir, exist_ok=True)
    info = collect(layer_dir)
    if not any(part["visible"] for part in info["layers"]):
        raise RuntimeError("出力にレイヤーが見つからない")
    add_depth(layer_dir, info)
    comp = composite(layer_dir, info)
    comp.save(os.path.join(out_dir, "composite.png"))
    if make_thumb:
        thumb(comp, os.path.join(out_dir, "thumb.jpg"))
    if make_psd:
        write_psd(layer_dir, info, os.path.join(out_dir, "layers.psd"))
    if make_zip:
        write_zip(layer_dir, info, os.path.join(out_dir, "layers.zip"), comp)
    with open(os.path.join(out_dir, "layers.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    return info


def agreement(dir_a: str, dir_b: str, info_a: dict, info_b: dict):
    """2つの結果の部位ごとの一致（alpha > 0.5 の IoU）と、全部位をまとめた重み付き IoU。キャンバスが違えば None。"""
    if (info_a["width"], info_a["height"]) != (info_b["width"], info_b["height"]):
        return None
    tags_b = {l["tag"]: l for l in info_b["layers"]}
    per, I, U = {}, 0, 0
    for la in info_a["layers"]:
        lb = tags_b.get(la["tag"])
        if lb is None or la["tag"] == "head":
            continue
        a = np.asarray(Image.open(os.path.join(dir_a, la["file"])).convert("RGBA"))[..., 3] > 127
        b = np.asarray(Image.open(os.path.join(dir_b, lb["file"])).convert("RGBA"))[..., 3] > 127
        i, u = int((a & b).sum()), int((a | b).sum())
        if u:
            per[la["tag"]] = round(i / u, 3)
            I += i
            U += u
    return {"per": per, "weighted": round(I / U, 3) if U else None}
