"""Папка з результатом: PNG-шари + manifest.json.

manifest.json — межа між різанням і анімацією. Анімація читає лише його, тож їй
байдуже, скільки шарів, яким режимом їх зроблено і чи правили PNG вручну.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .core import LayerStack
from .imaging import save_png

MANIFEST = "manifest.json"


@dataclass(frozen=True)
class LayerInfo:
    name: str
    file: str  # відносно папки проєкту
    depth: float  # 0 = далеко, 1 = близько
    parallax: float  # частка руху камери: фон рухається найменше, передній шар = 1


@dataclass(frozen=True)
class Manifest:
    source: str
    mode: str
    width: int
    height: int
    layers: list[LayerInfo]  # від найдальшого до найближчого
    # Рамка головного об'єкта (x0, y0, x1, y1) у частках фото, щоб не обрізати його в кадрі.
    subject: list[float] | None = None

    def write(self, folder: Path) -> None:
        text = json.dumps({"version": 1, **asdict(self)}, ensure_ascii=False, indent=2)
        (folder / MANIFEST).write_text(text + "\n", encoding="utf-8")

    @classmethod
    def read(cls, folder: Path) -> Manifest:
        data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        if data.pop("version") != 1:
            raise ValueError(f"{folder / MANIFEST}: невідома версія формату")
        data["layers"] = [LayerInfo(**layer) for layer in data["layers"]]
        return cls(**data)


def subject_box(stack: LayerStack) -> list[float] | None:
    front = next((layer for layer in stack.layers if layer.name == "front"), None)
    if front is None:
        return None
    solid = front.rgba[..., 3] > 127
    xs, ys = np.flatnonzero(solid.any(axis=0)), np.flatnonzero(solid.any(axis=1))
    if not len(xs):
        return None
    h, w = solid.shape
    return [round(float(v), 4) for v in (xs[0] / w, ys[0] / h, (xs[-1] + 1) / w, (ys[-1] + 1) / h)]


def parallax_for(index: int, count: int, back: float = 0.2) -> float:
    return 1.0 if count < 2 else round(back + (1 - back) * index / (count - 1), 3)


def write_project(folder: Path, stack: LayerStack, source: str, mode: str) -> Manifest:
    assets = folder / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    infos = []
    for i, layer in enumerate(stack.layers):
        file = f"assets/{i:02d}_{layer.name}.png"
        save_png(folder / file, layer.rgba)
        infos.append(
            LayerInfo(layer.name, file, round(layer.depth, 3), parallax_for(i, len(stack.layers)))
        )
    save_png(folder / "depth.png", np.round(stack.depth * 255).astype(np.uint8))
    h, w = stack.depth.shape
    manifest = Manifest(source, mode, w, h, infos, subject_box(stack))
    manifest.write(folder)
    return manifest
