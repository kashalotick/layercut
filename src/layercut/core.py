"""Ядро: спільні типи й цикл, який знімає з фото шар за шаром.

Тут немає нічого про конкретні моделі чи режими. Режим (див. modes.py) лише каже,
чим рахувати глибину, якими різаками знімати шари й чим домальовувати фон.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class Plate:
    """Те, що лишилося від фото на поточному кроці."""

    rgb: np.ndarray  # H×W×3, uint8
    depth: np.ndarray  # H×W, float32, 0 = найдальше, 1 = найближче
    real: np.ndarray  # H×W, bool: True — піксель із фото, False — домальований


@dataclass(frozen=True)
class Layer:
    name: str
    rgba: np.ndarray  # H×W×4, uint8, звичайна (не premultiplied) альфа
    depth: float  # середня глибина шару, 0..1


@dataclass(frozen=True)
class LayerStack:
    layers: list[Layer]  # від найдальшого до найближчого
    depth: np.ndarray  # карта глибини вихідного фото


class DepthEstimator(Protocol):
    def estimate(self, rgb: np.ndarray) -> np.ndarray:
        """Глибина 0..1 (1 = найближче) у розмірі фото."""


@dataclass(frozen=True)
class Cut:
    name: str
    alpha: np.ndarray  # H×W, float32, 0..1


class Cutter(Protocol):
    def cut(self, plate: Plate) -> list[Cut]:
        """Шари, які треба зняти, від найближчого; порожній список — знімати нічого."""


class Filler(Protocol):
    def fill(self, plate: Plate, alpha: np.ndarray) -> Plate:
        """Домальовує колір і глибину там, де щойно зняли шар."""


@dataclass(frozen=True)
class Pipeline:
    depth: DepthEstimator
    cutters: Sequence[Cutter]  # від найближчого шару до найдальшого
    filler: Filler

    def run(self, rgb: np.ndarray) -> LayerStack:
        depth = self.depth.estimate(rgb)
        plate = Plate(rgb, depth, np.ones(depth.shape, bool))
        layers: list[Layer] = []
        for cutter in self.cutters:
            for cut in cutter.cut(plate):
                layers.append(_make_layer(cut.name, plate, cut.alpha))
                plate = self.filler.fill(plate, cut.alpha)
        layers.append(_make_layer("back", plate, np.ones(depth.shape, np.float32)))
        return LayerStack(layers[::-1], depth)


def _make_layer(name: str, plate: Plate, alpha: np.ndarray) -> Layer:
    a = np.round(np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    rgb = plate.rgb.copy()
    rgb[a == 0] = 0  # невидимі пікселі лише роздувають PNG
    # Глибину шару рахуємо за справжніми пікселями: домальовані лише припущення.
    weights = alpha * plate.real
    if weights.sum() < 1:
        weights = alpha
    return Layer(name, np.dstack([rgb, a]), float(np.average(plate.depth, weights=weights)))


def composite(layers: Sequence[Layer]) -> np.ndarray:
    """Складає шари назад у пласке фото."""
    out = np.zeros((*layers[0].rgba.shape[:2], 3), np.float32)
    for layer in layers:
        a = layer.rgba[..., 3:].astype(np.float32) / 255
        out = out * (1 - a) + layer.rgba[..., :3] * a
    return np.round(out).astype(np.uint8)
