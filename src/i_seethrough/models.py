"""公開するモデル一式の解決と検証。

MANIFEST.json がファイル名・SHA-256・学習元の版を固定する。CLI は --models-dir から
マニフェストの名前で探し、見つかったモデルのハッシュを確かめられる。
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, Optional

from .pipeline import ModelError, ModelSet

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(HERE, "MANIFEST.json")
ROLES = ("body", "head", "refiner", "depth")


def load_manifest(path: str = MANIFEST_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def manifest_entries(manifest: Optional[dict] = None) -> Dict[str, dict]:
    m = manifest or load_manifest()
    return {e["role"]: e for e in m["models"]}


def resolve_models(models_dir: Optional[str] = None,
                   body: Optional[str] = None, head: Optional[str] = None,
                   refiner: Optional[str] = None, depth: Optional[str] = None,
                   manifest: Optional[dict] = None) -> ModelSet:
    """明示されたパスを優先し、残りは models_dir のマニフェスト名（と短い別名）から探す。"""
    entries = manifest_entries(manifest)
    d = models_dir or os.environ.get("I_SEETHROUGH_MODELS") or "models"

    def find(role: str, explicit: Optional[str]) -> Optional[str]:
        if explicit:
            return explicit
        if not d:
            return None
        names = [entries[role]["file"]]
        alias = f"{role}.onnx"
        if alias not in names:
            names.append(alias)
        for name in names:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
        return None

    return ModelSet(body=find("body", body), head=find("head", head),
                    refiner=find("refiner", refiner), depth=find("depth", depth))


@dataclass
class Verification:
    checked: Dict[str, str]
    mismatched: Dict[str, dict]
    missing: list

    @property
    def ok(self) -> bool:
        return not self.mismatched and not self.missing


def verify_models(models: ModelSet, manifest: Optional[dict] = None,
                  roles=ROLES) -> Verification:
    entries = manifest_entries(manifest)
    checked, bad, missing = {}, {}, []
    for role in roles:
        p = getattr(models, role)
        if not p:
            missing.append(role)
            continue
        if not os.path.isfile(p):
            raise ModelError(f"{role} のモデルがありません: {p}")
        digest = sha256_file(p)
        checked[role] = digest
        want = entries.get(role, {}).get("sha256")
        if want and digest != want:
            bad[role] = {"path": p, "sha256": digest, "expected": want}
    return Verification(checked=checked, mismatched=bad, missing=missing)


def describe_models(models: ModelSet) -> Dict[str, Optional[str]]:
    return {role: getattr(models, role) for role in ROLES}
