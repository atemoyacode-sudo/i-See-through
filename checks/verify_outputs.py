"""Read both CLI outputs and check that they describe the same layers."""

import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image, ImageChops
from psd_tools import PSDImage


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_png(archive, name):
    with Image.open(BytesIO(archive.read(name))) as image:
        check(image.format == "PNG", f"{name} is not a PNG")
        image.load()
        return image.copy()


def verify(directory):
    with ZipFile(directory / "layers.zip") as archive:
        check(archive.testzip() is None, "ZIP CRC verification failed")
        names = archive.namelist()
        check(len(names) == len(set(names)), "ZIP has duplicate entries")
        for name in names:
            path = PurePosixPath(name)
            check(not path.is_absolute() and ".." not in path.parts, f"Invalid ZIP path: {name}")
        manifest = json.loads(archive.read("layers.json"))
        check(manifest["schema_version"] == 1, "Unexpected manifest schema")
        check(manifest["stack_order"] == "back_to_front", "Unexpected layer order")
        check(manifest == json.loads((directory / "layers.json").read_text(encoding="utf-8")), "Manifest mismatch")
        size = manifest["width"], manifest["height"]
        for entry in manifest["layers"]:
            check("layers/" + entry["file"] in names, "Missing layer")
        source = read_png(archive, manifest["source"])
        check(source.size == size and source.mode == "RGBA", "Invalid source image")
        composite = Image.new("RGBA", size)
        psd = PSDImage.open(directory / "layers.psd")
        entries = [e for e in manifest["layers"] if not e["empty"]]
        check(psd.size == size and len(psd) == len(entries) + 1, "Unexpected PSD canvas or layer count")
        depth_count = 0
        for layer, entry in zip(psd, entries):
            name = entry["tag"]
            check(layer.name == name and layer.visible == entry["visible"], f"PSD order/visibility mismatch for {name}")
            rgba = read_png(archive, "layers/" + entry["file"])
            check(rgba.size == size and rgba.mode == "RGBA", f"Invalid RGBA layer {name}")
            bounds = rgba.getchannel("A").getbbox()
            check(bounds == tuple(entry["bbox"]) == layer.bbox, f"Bounds mismatch for {name}")
            stored_layer = layer.topil()
            check(stored_layer is not None and stored_layer.mode == "RGBA", f"PSD alpha missing for {name}")
            difference = ImageChops.difference(stored_layer, rgba.crop(bounds))
            check(difference.getbbox(alpha_only=False) is None, f"PSD color/alpha mismatch for {name}")
            if entry["visible"]:
                composite.alpha_composite(rgba)
            if name == "head":
                check("depth_file" not in entry and not entry["visible"], "Invalid merged head layer")
            elif manifest["depth"]:
                for key in ("raw_depth_file", "depth_file"):
                    depth = read_png(archive, "layers/" + entry[key])
                    check(depth.size == size and depth.mode == "L", f"Invalid depth map for {name}")
                depth_count += 1
        check(bool(depth_count) == manifest["depth"], "Depth presence mismatch")
        check(psd[-1].name == "source" and not psd[-1].visible, "Missing hidden source layer")
        difference = ImageChops.difference(source, psd[-1].topil())
        check(difference.getbbox(alpha_only=False) is None, "Source mismatch")
        difference = ImageChops.difference(composite, read_png(archive, manifest["composite"]))
        check(difference.getbbox(alpha_only=False) is None, "ZIP composite mismatch")
    print(f"{directory.name}: {size[0]} × {size[1]}, {len(entries)} PSD layers, {depth_count} linked depth maps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dirs", type=Path, nargs="+")
    for directory in parser.parse_args().output_dirs:
        verify(directory)
