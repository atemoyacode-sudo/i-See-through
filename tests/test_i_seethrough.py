"""i_seethrough の検査。onnxruntime / psd-tools が無い環境では、その検査だけ飛ばす。"""
import json
import os
import tempfile
import unittest

import numpy as np
from PIL import Image

from i_seethrough import cli, pipeline
from i_seethrough import layers as L  # noqa: E402
from i_seethrough.models import load_manifest, resolve_models, sha256_file, verify_models  # noqa: E402

WEIGHTS = vars(resolve_models())


def have_ort():
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def have_psd():
    try:
        import psd_tools  # noqa: F401
        return True
    except ImportError:
        return False


def sample_rgba(w=192, h=256):
    """人物の代わりの単純な絵: 不透明な楕円と、半透明の帯。"""
    img = np.zeros((h, w, 4), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    body = ((yy - h * 0.55) ** 2 / (h * 0.35) ** 2 + (xx - w * 0.5) ** 2 / (w * 0.25) ** 2) < 1
    face = ((yy - h * 0.25) ** 2 + (xx - w * 0.5) ** 2) < (w * 0.18) ** 2
    img[body] = [80, 90, 120, 255]
    img[face] = [230, 190, 170, 255]
    img[h // 2:h // 2 + 8, :, :] = [40, 40, 40, 128]
    return img


class TestCanvas(unittest.TestCase):
    def test_transparent_input_is_a_clear_error(self):
        img = np.zeros((64, 64, 4), np.uint8)
        with self.assertRaises(pipeline.EmptyInputError) as cm:
            pipeline.st_rect_canvas(img)
        self.assertIn("完全に透明", str(cm.exception))

    def test_rgba_required(self):
        with self.assertRaises(pipeline.EmptyInputError):
            pipeline.st_rect_canvas(np.zeros((64, 64, 3), np.uint8))

    def test_canvas_shape_and_content(self):
        c = pipeline.st_rect_canvas(sample_rgba())
        self.assertEqual(c.shape[2], 4)
        self.assertEqual(c.shape[0] % 64, 0)
        self.assertEqual(c.shape[1] % 64, 0)
        self.assertGreater(int(c[..., 3].max()), 0)


class TestModels(unittest.TestCase):
    def test_resolve_from_models_dir(self):
        with tempfile.TemporaryDirectory() as d:
            names = {"body": "i-seethrough-body-v4b_aug_wd.onnx", "head": "i-seethrough-head-v4b_aug_wd.onnx"}
            for role, name in names.items():
                open(os.path.join(d, name), "wb").close()
            m = resolve_models(d)
            self.assertEqual(m.body, os.path.join(d, names["body"]))
            self.assertEqual(m.head, os.path.join(d, names["head"]))
            self.assertIsNone(m.refiner)
            self.assertIsNone(m.depth)

    def test_missing_models_are_named(self):
        m = pipeline.ModelSet(body=None, head=None)
        with self.assertRaises(pipeline.ModelError) as cm:
            pipeline.load_sessions(m, use_refiner=True, use_depth=True)
        msg = str(cm.exception)
        for role in ("body", "head", "refiner", "depth"):
            self.assertIn(role, msg)

    def test_hash_mismatch_is_reported(self):
        manifest = load_manifest()
        entry = {e["role"]: e for e in manifest["models"]}["body"]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, entry["file"])
            with open(p, "wb") as f:
                f.write(b"not the published weights")
            m = pipeline.ModelSet(body=p, head=p)
            v = verify_models(m, manifest, roles=("body",))
            self.assertFalse(v.ok)
            self.assertIn("body", v.mismatched)

    def test_manifest_matches_local_weights(self):
        manifest = load_manifest()
        entries = {e["role"]: e for e in manifest["models"]}
        for role, path in WEIGHTS.items():
            if not path or not os.path.isfile(path):
                self.skipTest(f"{role} の重みが無い")
            self.assertEqual(sha256_file(path), entries[role]["sha256"], role)
            self.assertEqual(os.path.getsize(path), entries[role]["bytes"], role)
        self.assertEqual(sum(os.path.getsize(p) for p in WEIGHTS.values()), manifest["total_bytes"])


class TestCLI(unittest.TestCase):
    def test_existing_directory_is_preserved(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d, redirect_stderr(StringIO()):
            sentinel = Path(d) / "layers.psd"
            sentinel.write_bytes(b"previous")
            self.assertEqual(cli.main(["unused.png", "-o", d]), 2)
            self.assertEqual(sentinel.read_bytes(), b"previous")

    def test_missing_required_role_fails_verification(self):
        result = verify_models(pipeline.ModelSet(None, None), roles=("body", "head"))
        self.assertFalse(result.ok)
        self.assertEqual(result.missing, ["body", "head"])


class TestLayers(unittest.TestCase):
    def _layer_dir(self, d, with_depth=True):
        Image.fromarray(sample_rgba(), "RGBA").save(os.path.join(d, "src_img.png"))
        a = np.zeros((256, 192, 4), np.uint8)
        a[40:120, 50:140] = [200, 100, 90, 255]
        Image.fromarray(a, "RGBA").save(os.path.join(d, "face.png"))
        if with_depth:
            Image.fromarray(np.tile(np.arange(256, dtype=np.uint8)[:, None], (1, 192)), "L").save(
                os.path.join(d, "face_depth.png"))

    def test_zip_contains_everything_layers_json_references(self):
        with tempfile.TemporaryDirectory() as d:
            self._layer_dir(d)
            info = L.collect(d)
            L.add_depth(d, info)
            self.assertTrue(info["depth"])
            zip_path = os.path.join(d, "layers.zip")
            L.write_zip(d, info, zip_path)
            v = L.verify_zip(zip_path)
            self.assertTrue(v["ok"], v)
            import zipfile
            with zipfile.ZipFile(zip_path) as z:
                names = set(z.namelist())
                saved = json.loads(z.read("layers.json"))
            for layer in saved["layers"]:
                if layer.get("depth_file"):
                    self.assertIn("layers/" + layer["depth_file"], names)

    def test_no_depth_and_no_zip(self):
        with tempfile.TemporaryDirectory() as d:
            self._layer_dir(d, with_depth=False)
            info = L.finish(d, d, make_psd=False, make_zip=False)
            self.assertFalse(info["depth"])
            self.assertFalse(os.path.exists(os.path.join(d, "layers.zip")))

    def test_finish_writes_psd_and_zip(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "input")
            os.makedirs(src)
            self._layer_dir(src)
            info = L.finish(src, d, make_thumb=True, make_psd=have_psd())
            self.assertTrue(os.path.isfile(os.path.join(d, "layers.zip")))
            self.assertTrue(os.path.isfile(os.path.join(d, "layers.json")))
            self.assertTrue(os.path.isfile(os.path.join(d, "composite.png")))
            if have_psd():
                self.assertTrue(os.path.isfile(os.path.join(d, "layers.psd")))
            self.assertTrue(info["depth"])


@unittest.skipUnless(have_ort(), "onnxruntime が無い")
class TestInference(unittest.TestCase):
    def test_end_to_end_with_local_models(self):
        for role, p in WEIGHTS.items():
            if not p or not os.path.isfile(p):
                self.skipTest(f"{role} の重みが無い")
        models = pipeline.ModelSet(**WEIGHTS)
        sessions = pipeline.load_sessions(models, use_refiner=True, use_depth=True, threads=2)
        canvas = pipeline.st_rect_canvas(sample_rgba())
        res = pipeline.run(canvas, sessions)
        self.assertEqual(res.layers.shape[0], len(pipeline.TAGS))
        self.assertEqual(res.layers.shape[2:], canvas.shape[:2])
        self.assertIsNotNone(res.depth)
        self.assertEqual(res.depth.shape[0], len(pipeline.TAGS) - 1)
        self.assertIn("body_ms", res.times)
        self.assertIn("depth_ms", res.times)


if __name__ == "__main__":
    unittest.main()
