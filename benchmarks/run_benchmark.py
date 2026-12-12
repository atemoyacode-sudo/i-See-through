"""Measure inference and export separately with the installed package."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from i_seethrough import __version__  # noqa: E402
from i_seethrough.layers import finish, save_layers  # noqa: E402
from i_seethrough.models import load_manifest, resolve_models, sha256_file  # noqa: E402
from i_seethrough.pipeline import TAGS, load_image, load_sessions, run, st_rect_canvas  # noqa: E402

DEPTH_TAGS = [t for t in TAGS if t != "head"]

def machine() -> dict:
    def sysctl(key):
        if sys.platform != "darwin":
            return None
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    swap = sysctl("vm.swapusage") if sys.platform == "darwin" else None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "model": sysctl("hw.model"),
        "ram_gb": round(int(sysctl("hw.memsize") or 0) / 1e9, 1),
        "swap_before": swap,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pillow": Image.__version__,
    }


def ort_version() -> str:
    try:
        import onnxruntime
        return onnxruntime.__version__
    except ImportError:
        return "none"


def measure(models, inputs, runs: int, threads: int) -> dict:
    sessions = load_sessions(models, use_refiner=True, use_depth=True, threads=threads)
    report = {"runs": runs, "threads": threads, "inputs": {}, "peak_rss_gb": None}
    for name, path in inputs.items():
        canvas = st_rect_canvas(load_image(path))
        trials = []
        for _ in range(runs):
            t = time.perf_counter()
            res = run(canvas, sessions)
            trials.append({"inference_s": round(time.perf_counter() - t, 3), **res.times,
                           "tiles": res.refiner_tiles})
        # Time finish() after writing the individual PNGs.
        with tempfile.TemporaryDirectory() as d:
            layer_dir = os.path.join(d, "input")
            save_layers(layer_dir, TAGS, res.layers, DEPTH_TAGS, res.depth)
            Image.fromarray(canvas).save(os.path.join(layer_dir, "src_img.png"))
            t = time.perf_counter()
            finish(layer_dir, d)
            out_s = round(time.perf_counter() - t, 3)
        med = lambda k: round(statistics.median(t[k] for t in trials), 3)  # noqa: E731
        report["inputs"][name] = {
            "canvas": list(res.canvas),
            "inference_s_median": med("inference_s"),
            "inference_s_all": [t["inference_s"] for t in trials],
            "body_ms": med("body_ms"),
            "head_ms": med("head_ms"),
            "refiner_ms": med("refiner_ms"),
            "depth_ms": med("depth_ms"),
            "refiner_tiles": med("tiles"),
            "write_psd_zip_s": out_s,
        }
    if sys.platform in ("darwin", "linux"):
        import resource
        unit = 1 if sys.platform == "darwin" else 1024
        report["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e9, 2)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir")
    ap.add_argument("--inputs", nargs="+", default=["examples/iris.png"], help="image paths or label=path")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="benchmark-local.json")
    a = ap.parse_args(argv)
    if a.runs < 1 or not 1 <= a.threads <= 64:
        ap.error("Supply at least one run and 1 to 64 threads.")
    inputs = {}
    for spec in a.inputs:
        name, path = spec.split("=", 1) if "=" in spec else (os.path.splitext(os.path.basename(spec))[0], spec)
        if not os.path.isfile(path) or name in inputs:
            ap.error(f"Missing input or duplicate label: {name}")
        inputs[name] = path
    manifest = load_manifest()
    models = resolve_models(a.models_dir, manifest=manifest)
    weights = {}
    for entry in manifest["models"]:
        role = entry["role"]
        path = getattr(models, role)
        if not path or sha256_file(path) != entry["sha256"]:
            ap.error(f"Missing or incompatible model: {role}")
        weights[role] = {"sha256": entry["sha256"], "bytes": os.path.getsize(path), "matches_manifest": True}
    result = {"version": __version__, "machine": machine(), "onnxruntime": ort_version(),
              "weights": weights, "total_bytes": sum(w["bytes"] for w in weights.values())}
    result.update(measure(models, inputs, a.runs, a.threads))
    result["machine"]["swap_after"] = machine()["swap_before"]
    with open(a.out, "x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    print("saved", a.out, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
