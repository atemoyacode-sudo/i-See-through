"""Turn See-through teacher tars into training samples for the iGPU Stage 1 students.

    python prepare_data.py [--min-coverage 0.7] TAR_DIR [TAR_DIR ...] OUT_DIR

For each <name>.tar (see README.md) writes OUT_DIR/<name>.npz with
  body_src    (4, 384, 192)      uint8  source RGBA on the body canvas, letterboxed into 384x192
  body_layers (13, 4, 384, 192)  uint8  the 13 body-pass layers on the same frame
  head_src    (4, 192, 192)      uint8  the head crop the teacher saw (512 px -> 192)
  head_layers (11, 4, 192, 192)  uint8  the head-pass layers at head resolution (512 -> 192)
and appends a line to OUT_DIR/index.jsonl. Pictures whose teacher output failed or lacks
head_res are skipped with the reason.

--min-coverage drops pictures whose teacher layers covered less than that share of the opaque
source pixels ("coverage" in results_shard*.jsonl next to each TAR_DIR, one JSON object per image).
Low coverage mixes large non-character things (dragons, vehicles) with real misses of character
parts (a whole skirt or hat on no layer); students should not learn the misses. A picture with no
coverage record is skipped too when the option is set. Skips are written to index.jsonl, so use a
new OUT_DIR when changing the threshold.
"""
import io
import json
import os
import sys
import tarfile

import numpy as np
from PIL import Image

BODY_TAGS = ["front hair", "back hair", "head", "neck", "neckwear", "topwear", "handwear",
             "bottomwear", "legwear", "footwear", "tail", "wings", "objects"]
HEAD_TAGS = ["headwear", "face", "irides", "eyebrow", "eyewhite", "eyelash", "eyewear", "ears",
             "earwear", "nose", "mouth"]
BODY_HW = (384, 192)
HEAD_HW = (192, 192)


def letterbox(img: Image.Image, hw):
    """Fit RGBA `img` into an (H, W) frame keeping its aspect, centred, transparent padding."""
    H, W = hw
    w, h = img.size
    s = min(H / h, W / w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = img.resize((nw, nh), Image.LANCZOS)
    frame = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    frame.paste(small, ((W - nw) // 2, (H - nh) // 2))
    return frame, {"scale": s, "offset": [(W - nw) // 2, (H - nh) // 2], "src_wh": [w, h]}


def rgba(member_bytes):
    return Image.open(io.BytesIO(member_bytes)).convert("RGBA")


def convert(tar_path):
    with tarfile.open(tar_path) as tar:
        files = {m.name.split("/", 1)[1]: m for m in tar.getmembers() if m.isfile() and "/" in m.name}
        if not all(f"{t}.png" in files for t in BODY_TAGS) or "src_img.png" not in files:
            return None, "missing body layers"
        if not all(f"head_res/{t}.png" in files for t in HEAD_TAGS) or "src_head.png" not in files:
            return None, "missing head_res"
        read = lambda n: rgba(tar.extractfile(files[n]).read())
        body_src, frame = letterbox(read("src_img.png"), BODY_HW)
        body = [letterbox(read(f"{t}.png"), BODY_HW)[0] for t in BODY_TAGS]
        head_src = read("src_head.png").resize(HEAD_HW[::-1], Image.LANCZOS)
        head = [read(f"head_res/{t}.png").resize(HEAD_HW[::-1], Image.LANCZOS) for t in HEAD_TAGS]
    arr = lambda im: np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
    sample = {
        "body_src": arr(body_src),
        "body_layers": np.stack([arr(x) for x in body]),
        "head_src": arr(head_src),
        "head_layers": np.stack([arr(x) for x in head]),
    }
    return (sample, frame), None


def load_coverage(tar_dirs):
    cov = {}
    for d in tar_dirs:
        parent = os.path.dirname(os.path.abspath(d))
        for f in sorted(os.listdir(parent)):
            if f.startswith("results_shard") and f.endswith(".jsonl"):
                for line in open(os.path.join(parent, f)):
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("ok") and isinstance(r.get("coverage"), (int, float)):
                        cov[r["name"]] = float(r["coverage"])
    return cov


def main():
    args = sys.argv[1:]
    if "--help" in args:
        print(__doc__)
        return
    if len(args) < (4 if args[:1] == ["--min-coverage"] else 2):
        raise SystemExit(__doc__)
    min_cov = 0.0
    if args[:1] == ["--min-coverage"]:
        min_cov = float(args[1]); args = args[2:]
    *tar_dirs, out_dir = args
    if not tar_dirs:
        raise SystemExit(__doc__)
    cov = load_coverage(tar_dirs) if min_cov > 0 else {}
    if min_cov > 0:
        print(f"coverage records: {len(cov)}, below {min_cov}: {sum(c < min_cov for c in cov.values())}")
        if not cov:
            raise SystemExit("--min-coverage given but no results_shard*.jsonl found next to the tar folders")
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.jsonl")
    done = set()
    if os.path.exists(index_path):
        for line in open(index_path):
            try:
                done.add(json.loads(line)["name"])
            except (json.JSONDecodeError, KeyError):
                pass
    index = open(index_path, "a")
    tars = sorted(os.path.join(d, f) for d in tar_dirs for f in os.listdir(d) if f.endswith(".tar"))
    if len({os.path.basename(p) for p in tars}) != len(tars):
        raise ValueError("Teacher archive names must be unique")
    kept = skipped = 0
    for path in tars:
        name = os.path.basename(path)[:-4]
        if name in done:
            continue
        rec = {"name": name}
        if min_cov > 0 and cov.get(name, -1.0) < min_cov:
            rec.update(ok=False, reason=f"coverage {cov.get(name)} < {min_cov}"); skipped += 1
            index.write(json.dumps(rec) + "\n"); index.flush()
            continue
        result, reason = convert(path)
        if result is None:
            rec.update(ok=False, reason=reason); skipped += 1
        else:
            sample, frame = result
            np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), **sample)
            rec.update(ok=True, frame=frame); kept += 1
        index.write(json.dumps(rec) + "\n"); index.flush()
    print(f"converted {kept}, skipped {skipped}, already done {len(done)}")


if __name__ == "__main__":
    main()
