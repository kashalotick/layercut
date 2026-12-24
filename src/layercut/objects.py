"""Щоб предмет не ділився між шарами: лампа, моток мотузки чи віконна рама їдуть цілими."""

from __future__ import annotations

import cv2
import numpy as np

from .core import Plate
from .imaging import ellipse
from .models import Sam2


class WholeObjects:
    """Знаходить предмети, крізь які пройшла межа шару, і віддає їх одному шару.

    На контурі предмета глибина стрибає, і межа там на своєму місці. Якщо ж межа йде там,
    де глибина плавна, вона або ріже предмет, або перетинає стіл чи підлогу. Питаємо SAM,
    що в цій точці, і виправляємо лише предмети: вони невеликі й приблизно на одній глибині.
    """

    MAX_POINTS = 48
    MIN_IOU = 0.8
    MIN_AREA, MAX_AREA = 0.0004, 0.12
    MAX_DEPTH_SPREAD = 0.12
    # Предмети зазвичай стоять на чомусь ближчому, тому для ближнього шару досить третини.
    NEAR_SHARE = 0.33

    def __init__(self, sam: Sam2):
        self.sam = sam

    def __call__(self, plate: Plate, alpha: np.ndarray, protected: np.ndarray | None) -> np.ndarray:
        usable = plate.real if protected is None else plate.real & ~protected
        alpha = self.move_objects(plate, alpha, usable, protected)
        return drop_invented(drop_cut_strips(alpha, plate.depth, usable), plate.real)

    def move_objects(self, plate, alpha, usable, protected) -> np.ndarray:
        points = cut_points(alpha, plate.depth, usable, self.MAX_POINTS)
        if not points:
            return alpha
        prompts = dict(
            input_points=[[[[float(x), float(y)]] for x, y in points]],
            input_labels=[[[1]] * len(points)],
        )
        logits, ious = self.sam.masks(self.sam.encode(plate.rgb), alpha.shape, True, **prompts)
        logits, ious = logits.reshape(-1, *logits.shape[2:]), ious.ravel()

        size = logits.shape[:0:-1]
        small = {
            "near": cv2.resize(alpha, size, interpolation=cv2.INTER_AREA) > 0.5,
            "depth": cv2.resize(plate.depth, size, interpolation=cv2.INTER_AREA),
            "usable": cv2.resize(usable.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5,
        }
        fits = [m for m, iou in zip(logits, ious) if iou >= 0.4 and self.side_for(m > 0, **small) is not None]
        found = []
        for mask in self.confirm(plate.rgb, fits):
            side = self.side_for(mask > 0, **small)
            if side is not None:
                found.append((int((mask > 0).sum()), side, mask))
        # Від меншого до більшого: рішення для цілої лампи важливіше, ніж для її скла.
        for _, side, mask in sorted(found, key=lambda f: f[0]):
            alpha = self.move(plate.rgb, alpha, mask, side, protected)
        return alpha

    def confirm(self, rgb: np.ndarray, masks: list[np.ndarray]) -> list[np.ndarray]:
        """Перепитує SAM рамкою. Одна точка двозначна (скло чи вся лампа?), і оцінка
        правильної маски через це занижена; з рамкою питання однозначне."""
        if not masks:
            return []
        h, w = rgb.shape[:2]
        boxes = []
        for mask in masks:
            ys, xs = np.nonzero(mask > 0)
            kx, ky = w / mask.shape[1], h / mask.shape[0]
            box = xs.min() * kx, ys.min() * ky, (xs.max() + 1) * kx, (ys.max() + 1) * ky
            boxes.append([float(v) for v in box])
        logits, ious = self.sam.masks(self.sam.encode(rgb), (h, w), False, input_boxes=[boxes])
        result = []
        for before, after, iou in zip(masks, logits[:, 0], ious[:, 0]):
            a, b = before > 0, after > 0
            if iou >= self.MIN_IOU and (a & b).sum() >= 0.8 * (a | b).sum():
                result.append(after)
        return result

    def side_for(self, mask, near, depth, usable) -> float | None:
        """1 — весь предмет у ближній шар, 0 — у дальній, None — не чіпати."""
        if not self.MIN_AREA <= mask.mean() <= self.MAX_AREA:
            return None
        if (mask & usable).sum() < 0.8 * mask.sum():
            return None
        lo, hi = np.percentile(depth[mask], [5, 95])
        if hi - lo > self.MAX_DEPTH_SPREAD:
            return None
        share = float(near[mask].mean())
        if not 0.03 < share < 0.97:
            return None
        return 1.0 if share >= self.NEAR_SHARE else 0.0

    def move(self, rgb, alpha, logits, side: float, protected) -> np.ndarray:
        shape = self.sam.refine(rgb, logits)
        if side == 0:
            # Альфа з карти глибини трохи ширша за сам предмет; забираємо і цю облямівку.
            shape = cv2.dilate(shape, ellipse(max(1, max(alpha.shape) // 200)))
        if protected is not None:
            shape = np.where(protected, 0, shape)
        return (alpha * (1 - shape) + side * shape).astype(np.float32)


def cut_points(
    alpha: np.ndarray, depth: np.ndarray, usable: np.ndarray, limit: int
) -> list[tuple[int, int]]:
    """Точки (x, y), де межа шару проходить без стрибка глибини; рівномірно по кадру."""
    side = max(alpha.shape)
    near = (alpha > 0.5).astype(np.uint8)
    edge = cv2.dilate(near, ellipse(1)) != cv2.erode(near, ellipse(1))
    window = ellipse(max(1, side // 200))
    jump = cv2.dilate(depth, window) - cv2.erode(depth, window)
    inner = cv2.erode(usable.astype(np.uint8), ellipse(max(1, side // 100))) > 0
    ys, xs = np.nonzero(edge & (jump < 0.04) & inner)
    cell = side / 40
    picked: dict[tuple[int, int], tuple[int, int]] = {}
    for x, y in zip(xs, ys):
        picked.setdefault((int(x / cell), int(y / cell)), (int(x), int(y)))
    points = list(picked.values())
    step = max(1, -(-len(points) // limit))
    return points[::step]


def drop_invented(alpha: np.ndarray, real: np.ndarray, min_real: float = 0.15) -> np.ndarray:
    """Прибирає окремі плями, які майже повністю складаються з домальованого."""
    count, labels = cv2.connectedComponents((alpha > 0.02).astype(np.uint8), connectivity=8)
    total = np.bincount(labels.ravel(), weights=alpha.ravel(), minlength=count)
    seen = np.bincount(labels.ravel(), weights=(alpha * real).ravel(), minlength=count)
    drop = seen < min_real * total
    drop[0] = False
    return np.where(drop[labels], 0, alpha).astype(np.float32) if drop.any() else alpha


def drop_cut_strips(alpha: np.ndarray, depth: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Прибирає з шару обірвані шматки тонкого: рам, щогл, парканів.

    Довга рама плавно наближається до камери, і поріг глибини рве її посередині планки.
    Якщо тонка смужка обривається там, де глибина не стрибає, її продовження лишилося
    в дальньому шарі, тож віддаємо туди й смужку.
    """
    side = max(alpha.shape)
    near = (alpha > 0.5).astype(np.uint8)
    solid = cv2.morphologyEx(near, cv2.MORPH_OPEN, ellipse(max(2, side // 80)))
    grown = cv2.dilate(solid, ellipse(max(1, side // 400)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(near & (1 - grown), connectivity=8)

    window = ellipse(max(1, side // 200))
    jump = cv2.dilate(depth, window) - cv2.erode(depth, window)
    edge = (near > 0) & (cv2.erode(near, ellipse(1), borderValue=1) == 0)
    outline = np.bincount(labels[edge], minlength=count)
    open_end = np.bincount(labels[edge & (jump < 0.04) & usable], minlength=count)

    long = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) >= side / 40
    # Обірваний лише кінець: решта контуру — справжній край предмета.
    torn = (open_end >= 3) & (open_end < 0.5 * outline)
    drop = long & torn
    drop[0] = False
    if not drop.any():
        return alpha
    # Разом з облямівкою, але не зачіпаючи суцільного сусіда.
    gone = cv2.dilate(drop[labels].astype(np.uint8), ellipse(max(1, side // 200))) & (1 - solid)
    return np.where(gone > 0, 0, alpha).astype(np.float32)
