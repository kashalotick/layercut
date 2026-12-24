"""Дрібні операції над зображеннями, спільні для різних етапів."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_rgb(path: Path, max_side: int) -> np.ndarray:
    # PIL, а не cv2.imread: той на Windows не відкриває шляхи з кирилицею.
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.array(im)


def save_png(path: Path, pixels: np.ndarray) -> None:
    Image.fromarray(pixels).save(path, compress_level=4)


def scaled(shape: tuple[int, ...], max_side: int) -> tuple[int, int]:
    """Розмір (ширина, висота) для cv2.resize з довшою стороною не більше max_side."""
    h, w = shape[:2]
    k = min(1.0, max_side / max(h, w))
    return max(1, round(w * k)), max(1, round(h * k))


def ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


def depth_matte(depth: np.ndarray, level: float, feather: float) -> np.ndarray:
    """Альфа всього, що ближче за level.

    На похилій поверхні (стіл, підлога) перехід плавний, не ширший за feather. На пласкому
    предметі, глибина якого випадково збіглася з порогом, він різкий: напівпрозорий
    предмет лишив би свою копію в шарі позаду.
    """
    side = max(depth.shape)
    smooth = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), max(1, side / 400))
    slope = np.hypot(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)) / 8
    width = np.clip(slope * side / 50, 0.003, feather)
    t = np.clip((depth - level) / (2 * width) + 0.5, 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)


def guided_filter(guide_rgb: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Притягує розмиті краї src до справжніх контурів на фото (He et al., 2010)."""
    guide = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    src = src.astype(np.float32)

    def mean(x: np.ndarray) -> np.ndarray:
        return cv2.blur(x, (2 * radius + 1, 2 * radius + 1))

    mg, ms = mean(guide), mean(src)
    a = (mean(guide * src) - mg * ms) / (mean(guide * guide) - mg * mg + eps)
    b = ms - a * mg
    return mean(a) * guide + mean(b)
