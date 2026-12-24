"""Обгортки над нейромережами. Ваги завантажуються один раз, при першому фото."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Callable

import cv2
import numpy as np
import torch

from .core import Cut, Plate
from .device import pick_device
from .imaging import depth_matte, ellipse, guided_filter, smoothstep


class DepthAnything:
    """Depth Anything V2. За замовчуванням Small: лише її можна брати в комерцію."""

    def __init__(self, model_id: str = "depth-anything/Depth-Anything-V2-Small-hf"):
        self.model_id = model_id
        self.device = pick_device()

    @cached_property
    def _loaded(self):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        return AutoImageProcessor.from_pretrained(self.model_id), model.to(self.device).eval()

    @torch.inference_mode()
    def estimate(self, rgb: np.ndarray) -> np.ndarray:
        processor, model = self._loaded
        inputs = processor(images=rgb, return_tensors="pt").to(self.device)
        raw = model(**inputs).predicted_depth[0].float().cpu().numpy()
        lo, hi = np.percentile(raw, [0.5, 99.5])
        depth = np.clip((raw - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)
        h, w = rgb.shape[:2]
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(guided_filter(rgb, depth, max(2, max(h, w) // 250), 1e-3), 0, 1)


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 у частках кадру


class ObjectDetector:
    """Маленький детектор (13 МБ, класи COCO): каже, де на фото людина, тварина чи річ."""

    MIN_SCORE = 0.4

    def __init__(self):
        self.device = pick_device()

    @cached_property
    def _loaded(self):
        from torchvision.models import detection as zoo

        weights = zoo.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        model = zoo.ssdlite320_mobilenet_v3_large(weights=weights)
        return model.to(self.device).eval(), weights.meta["categories"]

    @torch.inference_mode()
    def detect(self, rgb: np.ndarray) -> list[Detection]:
        model, names = self._loaded
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device).float() / 255
        out = model([x])[0]
        boxes = (out["boxes"].cpu().numpy() / [w, h, w, h]).tolist()
        return [
            Detection(names[int(label)], float(score), tuple(box))
            for label, score, box in zip(out["labels"], out["scores"], boxes)
            if score >= self.MIN_SCORE
        ]


SURFACES = {"dining table", "bed"}  # на них стоять об'єкти, самі вони — не головне


def main_subjects(detections: list[Detection]) -> list[Detection]:
    """Головний об'єкт кадру; якщо це людина — разом з іншими людьми схожого розміру."""

    def area(d: Detection) -> float:
        x0, y0, x1, y1 = d.box
        return (x1 - x0) * (y1 - y0)

    def weight(d: Detection) -> float:
        x0, y0, x1, y1 = d.box
        offset = min(1.0, float(np.hypot(x0 + x1 - 1, y0 + y1 - 1)))
        return d.score * area(d) ** 0.5 * (1 - 0.5 * offset) * (2 if d.label == "person" else 1)

    found = [d for d in detections if d.label not in SURFACES and area(d) >= 0.02]
    if not found:
        return []
    main = max(found, key=weight)
    if main.label != "person":
        return [main]
    return [d for d in found if d.label == "person" and area(d) >= 0.25 * area(main)]


class Sam2:
    """SAM 2: обводить те, на що вказали точкою або рамкою."""

    def __init__(self, model_id: str = "facebook/sam2.1-hiera-small"):
        self.model_id = model_id
        self.device = pick_device()
        self._last: tuple[np.ndarray, list[torch.Tensor]] | None = None

    @cached_property
    def _loaded(self):
        from transformers import Sam2Model, Sam2Processor

        model = Sam2Model.from_pretrained(self.model_id)
        return Sam2Processor.from_pretrained(self.model_id), model.to(self.device).eval()

    @torch.inference_mode()
    def encode(self, rgb: np.ndarray) -> list[torch.Tensor]:
        """Найдовша частина SAM; для кількох запитів до одного фото рахуємо її раз."""
        if self._last is None or self._last[0] is not rgb:
            processor, model = self._loaded
            inputs = processor(images=rgb, return_tensors="pt").to(self.device)
            self._last = rgb, model.get_image_embeddings(inputs["pixel_values"])
        return self._last[1]

    @torch.inference_mode()
    def masks(
        self, encoded: list[torch.Tensor], shape: tuple[int, ...], multimask: bool, **prompts
    ) -> tuple[np.ndarray, np.ndarray]:
        """Для кожного з N об'єктів: логіти K масок (N×K×h×w) і власні оцінки SAM (N×K)."""
        processor, model = self._loaded
        inputs = processor(original_sizes=[list(shape[:2])], return_tensors="pt", **prompts)
        inputs = {k: v.to(self.device) for k, v in inputs.items() if k.startswith("input_")}
        out = model(image_embeddings=encoded, multimask_output=multimask, **inputs)
        return out.pred_masks[0].float().cpu().numpy(), out.iou_scores[0].float().cpu().numpy()

    @staticmethod
    def refine(rgb: np.ndarray, logits: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        clean = keep_main_blobs(logits > 0)
        # Усередині об'єкта альфа має бути повною, навіть де SAM вагалася; її логіти
        # потрібні тільки в пікселі від контуру, щоб точніше провести межу.
        m, px = clean.astype(np.uint8), ellipse(1)
        logits = np.where(clean, np.maximum(logits, 0.5), np.minimum(logits, -0.5)) * 3
        logits[cv2.erode(m, px, borderValue=1) > 0] = 8
        logits[cv2.dilate(m, px) == 0] = -8
        big = cv2.resize(logits.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        soft = 1 / (1 + np.exp(-np.clip(big, -20, 20)))
        soft = guided_filter(rgb, soft, max(2, max(h, w) // 300), 1e-4)
        # Поріг трохи вище середини: краще втратити піксель краю, ніж тягти облямівку фону.
        return smoothstep(soft, 0.4, 0.85).astype(np.float32)


# Виправляє альфу шару; третій аргумент — область, яку чіпати не можна.
Tidy = Callable[[Plate, np.ndarray, np.ndarray | None], np.ndarray]


class Sam2Subject:
    """Знаходить головний об'єкт без підказок від людини й вирізає його через SAM 2.

    Де шукати, підказує детектор. Якщо знайомого йому об'єкта немає, пробуємо сітку
    точок і беремо маску, край якої найкраще збігається з перепадом глибини.
    """

    name = "front"

    GRID = 9
    MIN_AREA, MAX_AREA = 0.01, 0.85
    MIN_IOU = 0.6
    BOX_MARGIN = 0.03
    MIN_SCORE = 0.03  # нижче цього вважаємо, що головного об'єкта немає (пейзаж тощо)

    def __init__(self, sam: Sam2 | None = None, tidy: Tidy | None = None):
        self.sam = sam or Sam2()
        self.tidy = tidy
        self.detector = ObjectDetector()

    def cut(self, plate: Plate) -> list[Cut]:
        found = self.find(plate)
        if not found:
            return []
        alpha = self.sam.refine(plate.rgb, np.max(found, axis=0))
        near = nearer_than(alpha, plate.depth)
        if self.tidy is not None:
            near = self.tidy(plate, near, alpha > 0.5)
        return [Cut(self.name, np.maximum(alpha, near))]

    def find(self, plate: Plate) -> list[np.ndarray]:
        """Логіти маски кожного головного об'єкта окремо."""
        encoded = self.sam.encode(plate.rgb)
        found = self._by_detection(plate, encoded)
        if not found:
            grid = self._by_grid(plate, encoded)
            found = [] if grid is None else [grid]
        return found

    def _by_detection(self, plate: Plate, encoded: list[torch.Tensor]) -> list[np.ndarray]:
        h, w = plate.depth.shape
        subjects = main_subjects(self.detector.detect(plate.rgb))
        if not subjects:
            return []
        boxes, centers = [], []
        for d in subjects:
            x0, y0, x1, y1 = d.box
            p = self.BOX_MARGIN  # детектор інколи підрізає край об'єкта
            boxes.append(
                [max(0, x0 - p) * w, max(0, y0 - p) * h, min(1, x1 + p) * w, min(1, y1 + p) * h]
            )
            centers.append([[(x0 + x1) / 2 * w, (y0 + y1) / 2 * h]])
        # Лише за рамкою SAM лишає в об'єкті дірки; точка в центрі це виправляє.
        prompts = dict(
            input_boxes=[boxes], input_points=[centers], input_labels=[[[1]] * len(centers)]
        )
        best, _ = self.sam.masks(encoded, (h, w), False, **prompts)
        options, ious = self.sam.masks(encoded, (h, w), True, **prompts)
        depth = cv2.resize(plate.depth, best.shape[:1:-1], interpolation=cv2.INTER_AREA)
        found = [
            complete(base[0], [m for m, iou in zip(more, scores) if iou >= 0.8], depth)
            for base, more, scores in zip(best, options, ious)
        ]
        share = (np.max(found, axis=0) > 0).mean()
        return found if self.MIN_AREA <= share <= self.MAX_AREA else []

    def _by_grid(self, plate: Plate, encoded: list[torch.Tensor]) -> np.ndarray | None:
        h, w = plate.depth.shape
        ticks = (np.arange(self.GRID) + 0.5) / self.GRID
        points = [[[float(x * w), float(y * h)]] for y in ticks for x in ticks]
        masks, ious = self.sam.masks(
            encoded, (h, w), True, input_points=[points], input_labels=[[[1]] * len(points)]
        )
        masks, ious = masks.reshape(-1, *masks.shape[2:]), ious.ravel()
        depth = cv2.resize(plate.depth, masks.shape[:0:-1], interpolation=cv2.INTER_AREA)
        scores = [
            iou * subject_score(m > 0, depth, self.MIN_AREA, self.MAX_AREA)
            if iou >= self.MIN_IOU
            else 0.0
            for m, iou in zip(masks, ious)
        ]
        best = int(np.argmax(scores))
        return masks[best] if scores[best] >= self.MIN_SCORE else None


def subject_score(mask: np.ndarray, depth: np.ndarray, min_area: float, max_area: float) -> float:
    """Наскільки маска схожа на головний об'єкт кадру; 0 — точно ні."""
    area = float(mask.mean())
    if not min_area <= area <= max_area:
        return 0.0
    m = mask.astype(np.uint8)
    band = ellipse(max(2, round(max(mask.shape) * 0.02)))
    inner = mask & (cv2.erode(m, band, borderValue=1) == 0)
    outer = ~mask & (cv2.dilate(m, band) > 0)
    if not inner.any() or not outer.any():
        return 0.0
    contrast = float(depth[inner].mean() - depth[outer].mean())
    if contrast <= 0:
        return 0.0
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    offset = np.hypot((xs.mean() / w - 0.5) / 0.5, (ys.mean() / h - 0.5) / 0.5)
    centrality = 1 - 0.6 * min(1.0, float(offset))
    # Підлога, стіл чи небо тягнуться від лівого краю до правого.
    spans = mask[:, 0].mean() > 0.05 and mask[:, -1].mean() > 0.05
    return contrast * centrality * area**0.25 * (0.4 if spans else 1.0)


def complete(base: np.ndarray, options: list[np.ndarray], depth: np.ndarray) -> np.ndarray:
    """Додає до маски частини, які SAM лишила в інших варіантах: ручку чашки, рукав.

    Беремо лише те, що на глибині самого об'єкта, щоб не прихопити фон. Усе — логіти h×w.
    """
    inside = base > 0
    if not inside.any():
        return base
    far, near = np.percentile(depth[inside], [10, 95])
    same_depth = (depth >= far - 0.02) & (depth <= near + 0.02)
    result = base.copy()
    for option in options:
        mask = option > 0
        if (mask & inside).sum() < 0.9 * inside.sum():
            continue  # це частина об'єкта, а не ширший варіант
        extra = mask & ~inside & same_depth
        if extra.sum() <= 0.5 * inside.sum():
            result[extra] = np.maximum(result[extra], option[extra])
    return result


def nearer_than(alpha: np.ndarray, depth: np.ndarray, gap: float = 0.06) -> np.ndarray:
    """Альфа всього, що ближче до камери за об'єкт: стіл, бочка на передньому плані тощо.

    Без цього воно потрапило б у середній шар, тобто опинилося позаду об'єкта
    й рухалося повільніше за нього.
    """
    subject = alpha > 0.5
    if not subject.any():
        return np.zeros_like(alpha)
    level = float(np.percentile(depth[subject], 90)) + gap
    near = depth_matte(depth, level, 0.03)
    # Від тонкого (ґрати, щогли) поріг глибини відриває клапті; лишаємо тільки суцільне.
    count, labels = cv2.connectedComponents((near > 0.02).astype(np.uint8))
    window = ellipse(max(1, max(alpha.shape) // 120))
    core = cv2.erode((near > 0.5).astype(np.uint8), window, borderValue=0)
    solid = np.zeros(count, bool)
    solid[np.unique(labels[core > 0])] = True
    solid[0] = False
    return np.where(solid[labels], near, 0).astype(np.float32)


def keep_main_blobs(mask: np.ndarray, min_share: float = 0.05) -> np.ndarray:
    """Прибирає дрібне сміття довкола маски й дрібні дірки в ній."""

    def drop_small(m: np.ndarray, limit: float) -> np.ndarray:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
        keep = stats[:, cv2.CC_STAT_AREA] >= limit
        keep[0] = False
        return keep[labels]

    mask = drop_small(mask, mask.sum() * min_share)
    return ~drop_small(~mask, mask.sum() * 0.005)
