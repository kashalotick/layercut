from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from pathlib import Path

from .hyperframes import MOTIONS, Animation, write_composition
from .project import MANIFEST, Manifest, write_project

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _size(text: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)[xх×](\d+)", text.strip().lower())  # x латинська або кирилична
    if not match or not all(int(n) >= 16 for n in match.groups()):
        raise argparse.ArgumentTypeError("розмір має вигляд 1920x1080")
    return int(match[1]), int(match[2])


def _between(lo: float, hi: float, cast=float):
    def parse(text: str):
        try:
            value = cast(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"«{text}» не є числом") from None
        if not lo <= value <= hi:
            raise argparse.ArgumentTypeError(f"має бути від {lo:g} до {hi:g}")
        return value

    return parse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="layercut", description="Розрізає фото на шари для паралаксу")
    commands = parser.add_subparsers(dest="command", required=True)

    motion = argparse.ArgumentParser(add_help=False)
    motion.add_argument("--size", type=_size, default=(1920, 1080), help="розмір відео (1920x1080)")
    motion.add_argument("--duration", type=_between(0.1, 600), default=5.0, help="секунди (5)")
    motion.add_argument("--motion", choices=MOTIONS, default="right", help="рух камери (right)")
    motion.add_argument(
        "--strength", type=_between(0, 0.1), default=0.02, help="сила паралаксу, 0..0.1 (0.02)"
    )

    split = commands.add_parser("split", parents=[motion], help="розрізати фото або папку з фото")
    split.add_argument("photos", nargs="+", type=Path, help="фото або папки")
    split.add_argument("-o", "--out", type=Path, default=Path("out"), help="куди зберегти (out)")
    split.add_argument("--mode", default="fast", help="fast — швидко, quality — LaMa домальовує фон (fast)")
    split.add_argument(
        "--max-side", type=_between(64, 8192, int), default=2560, help="зменшити більші фото (2560)"
    )

    animate = commands.add_parser("animate", parents=[motion], help="змінити рух у готовому проєкті")
    animate.add_argument("projects", nargs="+", type=Path, help="папки, які створив split")
    return parser


def collect_photos(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found += sorted(p for p in path.iterdir() if p.suffix.lower() in PHOTO_SUFFIXES)
        elif path.is_file():
            found.append(path)
        else:
            raise SystemExit(f"Не знайдено: {path}")
    unique = list({p.resolve(): p for p in found}.values())
    if not unique:
        raise SystemExit("Фото не знайдено")
    return unique


def project_names(photos: list[Path]) -> list[str]:
    """Імена папок; фото з однаковою назвою не перезаписують одне одного."""
    stems = Counter(p.stem.lower() for p in photos)
    names: list[str] = []
    taken: set[str] = set()
    for p in photos:
        base = p.stem if stems[p.stem.lower()] == 1 else f"{p.stem}_{p.suffix[1:].lower()}"
        name, n = base, 2
        while name.lower() in taken:
            name, n = f"{base}_{n}", n + 1
        taken.add(name.lower())
        names.append(name)
    return names


def run_split(args: argparse.Namespace, anim: Animation) -> int:
    photos = collect_photos(args.photos)

    # Важкі імпорти лише тут, щоб --help та animate відповідали миттєво.
    from .imaging import load_rgb
    from .modes import MODES

    from transformers.utils import logging

    logging.set_verbosity_error()
    logging.disable_progress_bar()

    if args.mode not in MODES:
        raise SystemExit(f"Немає режиму «{args.mode}». Є: {', '.join(MODES)}")
    pipeline = MODES[args.mode]()

    failed = 0
    for i, (photo, name) in enumerate(zip(photos, project_names(photos)), 1):
        started = time.perf_counter()
        folder = args.out / name
        try:
            stack = pipeline.run(load_rgb(photo, args.max_side))
            manifest = write_project(folder, stack, photo.name, args.mode)
            write_composition(folder, manifest, anim)
        except Exception as error:  # одне погане фото не має зупиняти всю папку
            failed += 1
            print(f"[{i}/{len(photos)}] {photo.name}: ПОМИЛКА — {error}", file=sys.stderr)
            continue
        layers = " + ".join(layer.name for layer in manifest.layers)
        print(f"[{i}/{len(photos)}] {photo.name} → {folder} ({layers}, {time.perf_counter() - started:.1f} с)")
    return 1 if failed else 0


def run_animate(args: argparse.Namespace, anim: Animation) -> int:
    for folder in args.projects:
        if not (folder / MANIFEST).is_file():
            raise SystemExit(f"{folder}: немає {MANIFEST}, спершу запусти split")
        print(write_composition(folder, Manifest.read(folder), anim))
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    anim = Animation(*args.size, args.duration, args.motion, args.strength)
    return run_split(args, anim) if args.command == "split" else run_animate(args, anim)


if __name__ == "__main__":
    raise SystemExit(main())
