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


def parallax(depths: list[float], back: float = 0.2) -> list[float]:
    """Швидкість кожного шару, від найдальшого: back … 1.

    Коли шарів багато, половину вирішує справжня глибина: двоє людей майже на одній
    відстані й рухаються майже однаково. Другу половину — порядок, щоб шари не злиплися.
    """
    count = len(depths)
    if count < 2:
        return [1.0] * count
    place = np.arange(count) / (count - 1)
    if count > 3:
        ordered = np.maximum.accumulate(depths)
        spread = ordered[-1] - ordered[0]
        if spread > 0:
            place = (place + (ordered - ordered[0]) / spread) / 2
    return [round(float(back + (1 - back) * p), 3) for p in place]


def write_project(folder: Path, stack: LayerStack, source: str, mode: str) -> Manifest:
    assets = folder / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    infos = []
    speeds = parallax([layer.depth for layer in stack.layers])
    for i, layer in enumerate(stack.layers):
        file = f"assets/{i:02d}_{layer.name}.png"
        save_png(folder / file, layer.rgba)
        infos.append(
            LayerInfo(layer.name, file, round(layer.depth, 3), speeds[i])
        )
    save_png(folder / "depth.png", np.round(stack.depth * 255).astype(np.uint8))
    h, w = stack.depth.shape
    manifest = Manifest(source, mode, w, h, infos, subject_box(stack))
    manifest.write(folder)
    return manifest
