"""Режими. Новий режим — це ще одна функція в MODES, решту коду чіпати не треба."""

from __future__ import annotations

from typing import Callable

from .classic import DepthSplit, FastFill
from .core import Pipeline
from .lama import LamaFill
from .models import DepthAnything, Sam2, Sam2Subject
from .objects import WholeObjects
from .planes import SubjectPlanes


def fast() -> Pipeline:
    return Pipeline(
        depth=DepthAnything(),
        cutters=[Sam2Subject(), DepthSplit("mid")],
        filler=FastFill(),
    )


def quality() -> Pipeline:
    sam = Sam2()
    tidy = WholeObjects(sam)
    return Pipeline(
        depth=DepthAnything(),
        # Зазвичай 3–6 шарів, щонайбільше 9: передній план, до трьох груп людей, до чотирьох планів за ними й фон.
        # Додаткові плани (clean=0.7) — лише там, де між ними справжній розрив глибини.
        cutters=[
            SubjectPlanes(sam, tidy),
            DepthSplit("mid4", tidy=tidy, planes=4, clean=0.7),
            DepthSplit("mid3", tidy=tidy, planes=3, clean=0.7),
            DepthSplit("mid2", tidy=tidy, planes=2, clean=0.3),
            DepthSplit("mid1", tidy=tidy, planes=2, clean=0.7),
        ],
        filler=LamaFill(),
    )


MODES: dict[str, Callable[[], Pipeline]] = {"fast": fast, "quality": quality}
