"""Генерує index.html для HyperFrames з manifest.json."""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path

from .project import Manifest

# Напрям руху камери: (зсув по x, зсув по y, наїзд) у частках сили ефекту.
MOTIONS: dict[str, tuple[float, float, float]] = {
    "right": (1, 0, 1),
    "left": (-1, 0, 1),
    "up": (0, -1, 1),
    "down": (0, 1, 1),
    "in": (0, 0, 3),
    "out": (0, 0, -3),
}


@dataclass(frozen=True)
class Animation:
    width: int = 1920
    height: int = 1080
    duration: float = 5.0
    motion: str = "right"
    strength: float = 0.02  # зсув переднього шару в частках сторони кадру


def layer_tween(anim: Animation, parallax: float) -> tuple[dict, dict]:
    """Початковий і кінцевий стан шару. Край картинки ніколи не заходить у кадр."""
    dx, dy, zoom = MOTIONS[anim.motion]
    s = anim.strength
    x, y = dx * s * anim.width * parallax, dy * s * anim.height * parallax
    # Найменший масштаб однаковий для всіх шарів і саме такий, щоб сховати зсув.
    base = 1 + 2 * s * max(abs(dx), abs(dy))
    near, far = base, base + abs(zoom) * s * parallax
    if zoom < 0:
        near, far = far, near
    start = {"x": -x, "y": -y, "scale": near}
    end = {"x": x, "y": y, "scale": far}
    return tuple({k: round(v, 4) + 0.0 for k, v in d.items()} for d in (start, end))


def photo_offset(frame: float, photo: float, lo: float, hi: float, headroom: float) -> float:
    """Зсув фото вздовж однієї осі, щоб об'єкт lo..hi (у частках фото) був у кадрі.

    Об'єкт, що не влазить, показуємо від початку: по вертикалі це голова.
    """
    size = (hi - lo) * photo
    room = frame * headroom
    if size + 2 * room <= frame:
        offset = frame / 2 - (lo + hi) / 2 * photo
    else:
        offset = room - lo * photo
    return min(0.0, max(frame - photo, offset))  # фото завжди вкриває весь кадр


def write_composition(folder: Path, manifest: Manifest, anim: Animation) -> Path:
    # Фото заповнює весь кадр; що саме обрізати, вирішує положення головного об'єкта.
    fit = max(anim.width / manifest.width, anim.height / manifest.height)
    w, h = manifest.width * fit, manifest.height * fit
    x0, y0, x1, y1 = manifest.subject or (0.5, 0.5, 0.5, 0.5)
    center = (x0 + x1) / 2  # по горизонталі завжди тримаємо середину об'єкта
    left = photo_offset(anim.width, w, center, center, 0)
    top = photo_offset(anim.height, h, y0, y1, 0.08)

    images, tweens = [], []
    for i, layer in enumerate(manifest.layers):
        element = f"layer-{i}-{layer.name}"
        images.append(
            f'      <img id="{html.escape(element)}" class="clip layer" src="{html.escape(layer.file)}" alt=""'
            f' data-start="0" data-duration="{anim.duration:g}" data-track-index="{i}"'
            f' style="z-index: {i + 1}" data-layout-allow-overflow />'
        )
        start, end = layer_tween(anim, layer.parallax)
        end |= {"duration": anim.duration, "ease": "sine.inOut"}
        tweens.append(
            f"      tl.fromTo({json.dumps('#' + element)}, {json.dumps(start)}, {json.dumps(end)}, 0);"
        )

    page = f"""<!doctype html>
<html lang="uk">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width={anim.width}, height={anim.height}" />
    <title>{html.escape(manifest.source)}</title>
    <script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>
    <style>
      html, body {{ margin: 0; background: #000; }}
      #root {{ position: relative; width: {anim.width}px; height: {anim.height}px; overflow: hidden; }}
      .layer {{
        position: absolute;
        left: {left:.2f}px;
        top: {top:.2f}px;
        width: {w:.2f}px;
        height: {h:.2f}px;
        max-width: none;
        /* центр кадру, а не фото: так край не з'явиться при будь-якому кадруванні */
        transform-origin: {anim.width / 2 - left:.2f}px {anim.height / 2 - top:.2f}px;
      }}
    </style>
  </head>
  <body>
    <div
      id="root"
      data-composition-id="main"
      data-start="0"
      data-duration="{anim.duration:g}"
      data-width="{anim.width}"
      data-height="{anim.height}"
    >
{chr(10).join(images)}
    </div>
    <script>
      window.__timelines = window.__timelines || {{}};
      const tl = gsap.timeline({{ paused: true }});
{chr(10).join(tweens)}
      window.__timelines["main"] = tl;
    </script>
  </body>
</html>
"""
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    return path
