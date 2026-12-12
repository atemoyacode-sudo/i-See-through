"""i-seethrough: 1枚のアニメ絵を部位レイヤーと深度に分ける CLI。

    python -m i_seethrough input.png --models-dir ./models -o out/
    python -m i_seethrough input.png --body body.onnx --head head.onnx --no-depth -o out/

モデルは body / head / refiner / depth の 4 つ。--models-dir に MANIFEST.json の名前で
置くか、--body などで個別に指定する。足りないモデルは名指しして止まる。
完全に透明な入力も、その場で明確なエラーになる。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from . import __version__
from .layers import finish, save_layers
from .models import describe_models, load_manifest, resolve_models, verify_models
from .pipeline import (TAGS, SeparationError, ModelError,
                       load_image, load_sessions, run, st_rect_canvas)

DEPTH_TAGS = [t for t in TAGS if t != "head"]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="i-seethrough",
        description="アニメ絵 1 枚を部位ごとの RGBA レイヤー・PSD/ZIP・部位深度に分ける（ONNX Runtime / CPU）。",
    )
    p.add_argument("input", nargs="?", help="入力画像（PNG/JPEG など）。'-' で標準入力")
    p.add_argument("-o", "--out", "--output-dir", help="出力先（既定: <入力名>.i-seethrough）")
    p.add_argument("--models-dir", help="モデル一式のフォルダ（既定: 環境変数 I_SEETHROUGH_MODELS または ./models）")
    p.add_argument("--body", help="体の生徒 ONNX（--models-dir より優先）")
    p.add_argument("--head", help="頭の生徒 ONNX")
    p.add_argument("--refiner", help="Refiner ONNX")
    p.add_argument("--depth", help="部位深度 ONNX")
    p.add_argument("--no-refiner", action="store_true", help="2段目（補完）を飛ばす")
    p.add_argument("--no-depth", action="store_true", help="3段目（深度）を飛ばす")
    p.add_argument("--no-source-rgb", action="store_true", help="見えている色を元の絵から取らない")
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1),
                   help="ONNX Runtime の CPU スレッド数（既定: 4）")
    p.add_argument("--verify-models", action=argparse.BooleanOptionalAction, default=True,
                   help="モデルの SHA-256 を MANIFEST.json と照合する（既定で照合）")
    p.add_argument("--no-psd", action="store_true", help="layers.psd を書かない")
    p.add_argument("--no-zip", action="store_true", help="layers.zip を書かない")
    p.add_argument("--no-thumb", action="store_true", help="thumb.jpg を書かない")
    p.add_argument("--check-models", action="store_true", help="モデルの解決とハッシュ確認だけして終わる")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--version", action="version", version=f"i-seethrough {__version__}")
    return p


def _export(args, output, canvas, result, record, start):
    """Stage every output together. Never reuse files from a previous run."""
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".i-seethrough-") as scratch:
        target = Path(scratch) / "result"
        layer_dir = str(target / "input")
        save_layers(layer_dir, TAGS, result.layers, DEPTH_TAGS, result.depth)
        Image.fromarray(canvas).save(target / "input" / "src_img.png")
        info = finish(layer_dir, str(target), make_thumb=not args.no_thumb,
                      make_psd=not args.no_psd, make_zip=not args.no_zip)
        record.update(
            parts=sum(not layer["empty"] for layer in info["layers"]),
            depth=info["depth"],
            depth_maps=sum("depth_file" in layer for layer in info["layers"]),
            total_s=round(time.perf_counter() - start, 3),
        )
        (target / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if os.path.lexists(output):
            raise SeparationError(f"出力先は既に存在します: {output}")
        target.rename(output)


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not 1 <= args.threads <= 64:
        parser.error("--threads must be between 1 and 64")
    if not args.check_models and not args.input:
        parser.error("入力画像を指定してください。")
    start = time.perf_counter()
    try:
        if not args.check_models:
            default = "i-seethrough_out" if args.input == "-" else Path(args.input).with_suffix(".i-seethrough")
            output = Path(args.out or default)
            if os.path.lexists(output):
                raise SeparationError(f"出力先は既に存在します: {output}")
            canvas = st_rect_canvas(load_image(sys.stdin.buffer if args.input == "-" else args.input))
        manifest = load_manifest()
        models = resolve_models(args.models_dir, args.body, args.head, args.refiner, args.depth,
                                manifest=manifest)
        roles = ["body", "head"]
        if not args.no_refiner:
            roles.append("refiner")
        if not args.no_depth:
            roles.append("depth")
        digests = None
        if args.verify_models or args.check_models:
            verification = verify_models(models, manifest, roles=roles)
            if verification.missing:
                raise ModelError("モデルが足りません: " + ", ".join(verification.missing))
            if verification.mismatched:
                raise ModelError("SHA-256 mismatch: " + ", ".join(verification.mismatched))
            digests = verification.checked
        if args.check_models:
            print(json.dumps({"models": describe_models(models), "sha256": digests}, indent=2))
            return 0

        t = time.perf_counter()
        sessions = load_sessions(models, use_refiner=not args.no_refiner, use_depth=not args.no_depth,
                                 threads=args.threads)
        load_s = round(time.perf_counter() - t, 3)
        result = run(canvas, sessions, use_refiner=not args.no_refiner,
                     use_source_rgb=not args.no_source_rgb, use_depth=not args.no_depth)
        record = {
            "version": __version__, "canvas": result.canvas, "head_box": result.head_box,
            "provider": "CPUExecutionProvider", "threads": args.threads, "load_s": load_s,
            "times": result.times, "refiner_tiles": result.refiner_tiles, "refiner": not args.no_refiner,
            "source_rgb": not args.no_source_rgb, "model_sha256": digests,
            "models": {role: Path(getattr(models, role)).name for role in roles},
            "host": {"os": platform.system(), "python": platform.python_version(), "machine": platform.machine()},
        }
        _export(args, output, canvas, result, record, start)
        if not args.quiet:
            print(json.dumps(record, indent=2))
            print(f"Wrote {output}")
        return 0
    except (RuntimeError, OSError, ValueError) as error:
        print(f"i-seethrough: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("i-seethrough: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
