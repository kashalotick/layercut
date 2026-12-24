"""Етапи без нейромереж: поділ за глибиною та швидке заповнення фону."""

from __future__ import annotations

import cv2
import numpy as np

from .core import Cut, Plate
from .imaging import depth_matte, ellipse, scaled


def split_level(values: np.ndarray, reach: float = 0.08, planes: int = 2) -> float:
    """Поріг, за яким починається найближчий із кількох планів.

    Метод Оцу, зсунутий у найближчу западину гістограми: сам він може пройти точно крізь
    предмет і розрізати його між двома шарами.
    """
    as_byte = (values * 255).astype(np.uint8)
    if planes == 2:
        otsu, _ = cv2.threshold(as_byte, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        otsu = nearest_plane_start(as_byte, planes)
    counts = np.bincount(as_byte.ravel(), minlength=256).astype(np.float32)
    counts = cv2.GaussianBlur(counts[None], (0, 0), 3)[0]
    lo, hi = max(1, int(otsu - reach * 255)), min(254, int(otsu + reach * 255))
    window = counts[lo : hi + 1]
    # З кількох однаково порожніх місць беремо найближче до Оцу.
    empty = np.flatnonzero(window <= window.min() + 0.02 * window.max()) + lo
    return float(empty[np.argmin(np.abs(empty - otsu))]) / 255


def nearest_plane_start(as_byte: np.ndarray, planes: int, bins: int = 64) -> float:
    """Оцу для кількох планів: ділить глибини на групи з найменшим розкидом усередині."""
    counts = np.bincount(as_byte.ravel() // (256 // bins), minlength=bins).astype(np.float64)
    values = np.arange(bins, dtype=np.float64)
    n = np.concatenate([[0], np.cumsum(counts)])
    s = np.concatenate([[0], np.cumsum(counts * values)])
    # score[k][j] — найкращий поділ перших j комірок на k груп (більше = краще).
    a, b = np.triu_indices(bins + 1, 1)
    gain = np.full((bins + 1, bins + 1), -np.inf)
    weight = n[b] - n[a]
    gain[a, b] = np.where(weight > 0, (s[b] - s[a]) ** 2 / np.maximum(weight, 1), 0)
    score, last = gain[0], np.zeros(bins + 1, int)
    for _ in range(planes - 1):
        options = score[:, None] + gain
        last = options.argmax(axis=0)
        score = options.max(axis=0)
    return float(last[bins] * (256 // bins))


class DepthSplit:
    """Знімає все, що ближче за поріг. Поріг шукає сам."""

    MIN_SHARE = 0.03  # менший шар не вартий окремого файлу
    MIN_RANGE = 0.08  # решта кадру практично пласка

    def __init__(self, name: str = "mid", feather: float = 0.05, tidy=None, planes: int = 2, clean: float = 0):
        self.name = name
        self.planes = planes  # на скільки планів ділити те, що лишилося; знімаємо найближчий
        self.clean = clean  # яка частка межі має йти по стрибку глибини; 0 — не перевіряти
        self.feather = feather
        self.tidy = tidy  # див. objects.WholeObjects

    def cut(self, plate: Plate) -> list[Cut]:
        alpha = self._alpha(plate)
        return [] if alpha is None else [Cut(self.name, alpha)]

    def _alpha(self, plate: Plate) -> np.ndarray | None:
        # Домальоване ні на що не впливає: інакше шар міг би складатися з самих вигадок.
        real = plate.real
        if real.mean() < self.MIN_SHARE:
            return None
        lo, hi = np.percentile(plate.depth[real], [1, 99])
        if hi - lo < self.MIN_RANGE:
            return None
        norm = np.clip((plate.depth - lo) / (hi - lo), 0, 1)
        t = split_level(norm[real], planes=self.planes)
        # На різкому контурі глибини край виходить різким, на похилій підлозі — м'яким.
        alpha = depth_matte(norm.astype(np.float32), t, self.feather)
        if self.clean and clean_border(alpha, norm, real) < self.clean:
            return None
        if self.tidy is not None:
            alpha = self.tidy(plate, alpha, None)
        share = alpha[real].sum() / alpha.size
        return alpha if self.MIN_SHARE <= share <= 1 - self.MIN_SHARE else None


def clean_border(alpha: np.ndarray, depth: np.ndarray, real: np.ndarray) -> float:
    """Яка частка межі шару йде по стрибку глибини (depth — 0..1 у межах того, що лишилося).

    Решта межі проходить крізь щось суцільне: стіну, стіл, шибку. Такий шар краще не знімати.
    """
    side = max(alpha.shape)
    near = (alpha > 0.5).astype(np.uint8)
    edge = (near > 0) & (cv2.erode(near, ellipse(1), borderValue=1) == 0)
    edge &= cv2.erode(real.astype(np.uint8), ellipse(max(1, side // 100))) > 0
    if edge.sum() < side / 20:
        return 0.0
    window = ellipse(max(1, side // 200))
    jump = cv2.dilate(depth, window) - cv2.erode(depth, window)
    return float((jump[edge] > 0.15).mean())


def _inpaint(img: np.ndarray, hole: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return cv2.inpaint(img, hole, 5, cv2.INPAINT_TELEA)
    # На float32 cv2.inpaint нестабільний і видає шахівницю далеко за межами 0..1.
    as_int = np.round(np.clip(img, 0, 1) * 65535).astype(np.uint16)
    return cv2.inpaint(as_int, hole, 5, cv2.INPAINT_TELEA).astype(np.float32) / 65535


class FastFill:
    """Швидке заповнення: рахує на зменшеній копії, тож дірка виходить розмитою.

    У паралаксі з-під шару визирає лише вузька смужка, для простих сцен цього досить.
    """

    WORK_SIDE = 512

    def fill(self, plate: Plate, alpha: np.ndarray) -> Plate:
        side = max(alpha.shape)
        # Запас довкола шару, щоб у заповнення не затік колір його краю. Карта глибини
        # на контурах розмитіша за фото, тому для неї запас більший.
        # Колір замінюємо лише там, де шар справді непрозорий: крізь напівпрозорі місця
        # (плавний перехід на столі чи підлозі) видно фон, і він має лишитися чітким.
        # Вузький край різкого контуру однаково накриває запас.
        color_hole = _grow(alpha > 0.95, max(2, side // 200))
        depth_hole = _grow(alpha > 0.05, max(3, side // 40))
        rgb = _blend(plate.rgb, self.paint(plate.rgb, color_hole), color_hole)
        depth = _blend(plate.depth, self._smooth_fill(plate.depth, depth_hole), depth_hole)
        return Plate(
            np.clip(np.round(rgb), 0, 255).astype(np.uint8),
            np.clip(depth, 0, 1).astype(np.float32),
            plate.real & ~depth_hole,
        )

    def paint(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
        """Нові кольори для дірки. Поза діркою результат не використовується."""
        return self._smooth_fill(rgb, hole)

    def _smooth_fill(self, src: np.ndarray, hole: np.ndarray) -> np.ndarray:
        h, w = hole.shape
        size = scaled(hole.shape, self.WORK_SIDE)
        small_hole = (cv2.resize(hole.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        if small_hole.all():
            return src.astype(np.float32)
        filled = _inpaint(cv2.resize(src, size, interpolation=cv2.INTER_AREA), small_hole)
        # Телеа лишає промені від країв дірки; розмиття прибирає їх лише всередині неї.
        soft = cv2.GaussianBlur(filled, (0, 0), 5)
        filled = np.where(small_hole[..., None] if src.ndim == 3 else small_hole, soft, filled)
        return cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)


def _grow(mask: np.ndarray, margin: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), ellipse(margin)) > 0


def _blend(old: np.ndarray, new: np.ndarray, hole: np.ndarray) -> np.ndarray:
    k = hole.astype(np.float32)
    k = np.maximum(k, cv2.GaussianBlur(k, (0, 0), max(1, max(hole.shape) / 600)))
    if old.ndim == 3:
        k = k[..., None]
    return old * (1 - k) + new * k
