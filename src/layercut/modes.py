"""Режими. Новий режим — це ще одна функція в MODES, решту коду чіпати не треба."""

from __future__ import annotations

from typing import Callable

from .classic import DepthSplit, FastFill
from .core import Pipeline
from .lama import LamaFill
from .models import DepthAnything, Sam2, Sam2Subject
from .objects import WholeObjects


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
        cutters=[Sam2Subject(sam, tidy), DepthSplit("mid", tidy=tidy)],
        filler=LamaFill(),
    )


MODES: dict[str, Callable[[], Pipeline]] = {"fast": fast, "quality": quality}
