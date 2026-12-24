"""Кілька планів замість одного переднього: люди й предмети розкладені за відстанню."""

from __future__ import annotations

import cv2
import numpy as np

from .core import Cut, Plate
from .imaging import ellipse
from .models import Sam2Subject, nearer_than


class SubjectPlanes(Sam2Subject):
    """Як Sam2Subject, але віддає кілька шарів: передній план і людей на різній відстані."""

    DEPTH_GAP = 0.15  # менша різниця глибини не варта окремого шару
    MAX_GROUPS = 3
    MIN_SHARE = 0.01  # менший передній план лишається з людьми

    def cut(self, plate: Plate) -> list[Cut]:
        groups = self._groups(plate)
        if not groups:
            return []
        everyone = np.max(groups, axis=0) > 0.5
        near = nearer_than(groups[0], plate.depth)
        if self.tidy is not None:
            near = self.tidy(plate, near, everyone)
        near = np.where(everyone, 0, near).astype(np.float32)

        # Те, чого люди торкаються (стіл, бочка в руках), їде з ними, решта — окремо.
        attached, apart = split_by_contact(near, everyone)
        cuts = []
        if (apart > 0.5).mean() >= self.MIN_SHARE:
            cuts.append(Cut("near", apart))
        else:
            attached = near
        hidden = apart > 0.5 if cuts else np.zeros(everyone.shape, bool)
        for i, alpha in enumerate(groups):
            if i == 0:
                alpha = np.maximum(alpha, np.where(everyone | hidden, 0, attached))
            taken = hidden
            hidden = hidden | (alpha > 0.5)
            alpha = extend_under(np.where(taken, 0, alpha), taken)
            cuts.append(Cut("front" if i == 0 else f"front{i + 1}", alpha.astype(np.float32)))
        return cuts

    def _groups(self, plate: Plate) -> list[np.ndarray]:
        """Альфи груп людей, від найближчої. Люди на одній глибині — одна група."""
        found = self.find(plate)
        if not found:
            return []
        depth = cv2.resize(plate.depth, found[0].shape[::-1], interpolation=cv2.INTER_AREA)
        items = sorted(
            ((float(np.median(depth[m > 0])), m) for m in found if (m > 0).any()),
            key=lambda item: -item[0],
        )
        groups: list[list[np.ndarray]] = []
        previous = None
        for level, mask in items:
            apart = previous is None or previous - level > self.DEPTH_GAP
            if apart and len(groups) < self.MAX_GROUPS:
                groups.append([])
            groups[-1].append(mask)
            previous = level
        return [self.sam.refine(plate.rgb, np.max(g, axis=0)) for g in groups]


def split_by_contact(near: np.ndarray, subject: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ділить передній план на те, що торкається об'єкта, і решту."""
    reach = ellipse(max(2, max(near.shape) // 60))
    touch = cv2.dilate(subject.astype(np.uint8), reach) > 0
    count, labels = cv2.connectedComponents((near > 0.02).astype(np.uint8))
    held = np.zeros(count, bool)
    held[np.unique(labels[touch])] = True
    held[0] = False
    inside = held[labels]
    return np.where(inside, near, 0).astype(np.float32), np.where(inside, 0, near).astype(np.float32)


def extend_under(alpha: np.ndarray, hidden: np.ndarray) -> np.ndarray:
    """Продовжує шар трохи під ближчий, який його затуляє.

    Інакше, щойно ближчий зсунеться, стане видно рівний зріз.
    """
    if not hidden.any():
        return alpha
    side = max(alpha.shape)
    seam = cv2.dilate(hidden.astype(np.uint8), ellipse(max(1, side // 400))) > 0
    grown = cv2.dilate(alpha, ellipse(max(2, side // 60)))
    return np.where(seam, np.maximum(alpha, grown), alpha).astype(np.float32)
