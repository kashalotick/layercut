"""Швидкі тести: без нейромереж і завантажень, на синтетичній сцені."""

import re

import numpy as np
import pytest
import torch
from PIL import Image

from layercut import cli, modes
from layercut.classic import DepthSplit, FastFill, clean_border, split_level
from layercut.core import Cut, Pipeline, Plate, composite
from layercut.hyperframes import MOTIONS, Animation, layer_tween, photo_offset, write_composition
from layercut.imaging import depth_matte
from layercut.lama import BigLama, LamaFill
from layercut.models import Detection, Sam2, complete, main_subjects, nearer_than, subject_score
from layercut.objects import WholeObjects, cut_points, drop_cut_strips, drop_invented
from layercut.planes import SubjectPlanes
from layercut.project import Manifest, parallax

H, W = 120, 160


def scene():
    """Небо (далеко), стіна праворуч (середина), червоний об'єкт у центрі (близько)."""
    rgb = np.full((H, W, 3), (90, 140, 220), np.uint8)
    depth = np.full((H, W), 0.05, np.float32)
    rgb[:, 110:] = (120, 110, 90)
    depth[:, 110:] = 0.5
    rgb[40:100, 60:95] = (220, 30, 30)
    depth[40:100, 60:95] = 0.95
    return rgb, depth


class FakeDepth:
    def estimate(self, rgb):
        return scene()[1]


class FakeSubject:
    def cut(self, plate):
        return [Cut("front", (plate.depth > 0.8).astype(np.float32))]


class NoSubject:
    def cut(self, plate):
        return []


def fake_mode(subject=FakeSubject):
    return Pipeline(FakeDepth(), [subject(), DepthSplit("mid")], FastFill())


def test_layers_go_from_back_to_front_and_rebuild_the_photo():
    rgb, _ = scene()
    stack = fake_mode().run(rgb)
    assert [layer.name for layer in stack.layers] == ["back", "mid", "front"]
    assert (stack.layers[0].rgba[..., 3] == 255).all()
    assert np.abs(composite(stack.layers).astype(int) - rgb).mean() < 2


def test_removed_subject_leaves_no_trace_in_the_background():
    back = fake_mode().run(scene()[0]).layers[0].rgba.astype(int)
    assert back[70, 77, 0] < 130 and back[70, 77, 2] > 100  # синє небо, а не червоний об'єкт


def test_photo_without_subject_still_splits():
    names = [layer.name for layer in fake_mode(NoSubject).run(scene()[0]).layers]
    assert names == ["back", "mid"]


def test_any_number_of_layers():
    """Quality Mode додаватиме різаки; ядро й експорт не повинні знати про число 3."""

    class Band:
        def __init__(self, name, level):
            self.name, self.level = name, level

        def cut(self, plate):
            return [Cut(self.name, (plate.depth > self.level).astype(np.float32))]

    cutters = [Band(f"l{i}", level) for i, level in enumerate((0.8, 0.6, 0.4, 0.2))]
    ramp = np.tile(np.linspace(0, 1, W, dtype=np.float32), (H, 1))

    class Ramp:
        def estimate(self, rgb):
            return ramp

    assert len(Pipeline(Ramp(), cutters, FastFill()).run(scene()[0]).layers) == 5


def test_fill_stays_in_range_for_depth():
    # cv2.inpaint на float32 розходиться; тут це перетворилося б на шахівницю з 0 і 1.
    ramp = np.tile(np.linspace(0, 1, W, dtype=np.float32), (H, 1))
    hole = np.zeros((H, W), np.float32)
    hole[30:90, 40:120] = 1
    plate = FastFill().fill(Plate(scene()[0], ramp, np.ones((H, W), bool)), hole)
    assert np.abs(plate.depth - ramp).max() < 0.35
    assert np.abs(np.diff(plate.depth, axis=1)).max() < 0.1
    assert not plate.real[60, 80] and plate.real[5, 5]


def test_flat_depth_gives_no_mid_layer():
    flat = np.full((H, W), 0.4, np.float32)
    assert DepthSplit().cut(Plate(scene()[0], flat, np.ones((H, W), bool))) == []


def test_person_beats_objects_and_group_stays_together():
    big = Detection("person", 0.9, (0.1, 0.1, 0.4, 0.9))
    friend = Detection("person", 0.8, (0.5, 0.2, 0.8, 0.9))
    passerby = Detection("person", 0.9, (0.9, 0.4, 1.0, 0.65))
    car = Detection("car", 0.9, (0.3, 0.3, 0.8, 0.9))
    table = Detection("dining table", 0.99, (0, 0, 1, 1))
    assert main_subjects([car, big, table, passerby, friend]) == [big, friend]
    assert main_subjects([table, car]) == [car]
    assert main_subjects([table]) == []


def test_subject_score_prefers_whole_object():
    _, depth = scene()
    whole = depth > 0.8
    part = np.zeros_like(whole)
    part[50:80, 65:90] = True
    assert subject_score(whole, depth, 0.01, 0.85) > subject_score(part, depth, 0.01, 0.85)
    assert subject_score(~whole, depth, 0.01, 0.85) == 0


def test_everything_nearer_moves_with_the_subject():
    subject = np.zeros((H, W), np.float32)
    subject[20:90, 50:90] = 1
    depth = np.where(subject > 0, 0.5, 0.1).astype(np.float32)
    depth[90:, :] = 0.9  # стіл на всю ширину
    depth[60:90, 130:] = 0.8  # бочка, що не торкається людини
    depth[:80, 10] = 0.95  # тонка щогла: лише клапоть, не окремий предмет
    near = nearer_than(subject, depth)
    assert near[105, 5] == 1 and near[105, 150] == 1 and near[75, 145] == 1
    assert near[40, 10] == 0
    assert near[40, 110] == 0  # фон не чіпаємо


def test_continuous_table_is_split_in_front_of_the_subject():
    # Стіл плавно йде від рук до камери: стрибка глибини немає, але ближня частина — спереду.
    subject = np.zeros((H, W), np.float32)
    subject[20:60, 50:90] = 1
    depth = np.full((H, W), 0.1, np.float32)
    depth[60:] = np.linspace(0.5, 1, H - 60, dtype=np.float32)[:, None]
    depth[20:60, 50:90] = 0.5
    near = nearer_than(subject, depth)
    assert near[-1].min() == 1 and near[61].max() == 0


def test_soft_edge_only_on_slopes():
    slope = np.tile(np.linspace(0, 1, H, dtype=np.float32)[:, None], (1, W))
    matte = depth_matte(slope, 0.5, 0.05)
    assert ((matte > 0.05) & (matte < 0.95)).any(axis=1).sum() >= 4
    lamp = np.full((H, W), 0.1, np.float32)
    lamp[40:80, 70:80] = 0.52  # трохи ближче за поріг: непрозора, а не напівпрозора
    assert depth_matte(lamp, 0.5, 0.05)[60, 75] == 1


class FakeSam:
    """На будь-яку підказку відповідає тими самими масками."""

    refine = staticmethod(Sam2.refine)

    def __init__(self, *masks, iou=0.6):
        self.logits = np.stack([np.where(m, 8, -8).astype(np.float32) for m in masks])
        self.iou = iou

    def encode(self, rgb):
        return []

    def masks(self, encoded, shape, multimask, input_points=None, input_boxes=None, **_):
        if input_boxes is not None:  # рамка точно збігається з однією з масок
            picked = []
            for x0, y0, x1, y1 in input_boxes[0]:
                box = np.zeros((H, W), bool)
                box[int(y0) : int(y1), int(x0) : int(x1)] = True
                picked.append(max(self.logits, key=lambda m: ((m > 0) & box).sum() / ((m > 0) | box).sum()))
            return np.stack(picked)[:, None], np.full((len(picked), 1), 0.95)
        n = len(input_points[0])
        return np.repeat(self.logits[None], n, axis=0), np.full((n, len(self.logits)), self.iou)


def lamp_scene():
    """Лампа, верх якої трохи далі за поріг 0.5, а низ трохи ближче."""
    depth = np.full((H, W), 0.1, np.float32)
    depth[30:80, 70:95] = np.linspace(0.47, 0.53, 50, dtype=np.float32)[:, None]
    lamp = depth > 0.4
    return Plate(scene()[0], depth, np.ones((H, W), bool)), lamp, (depth > 0.5).astype(np.float32)


def test_object_cut_by_the_border_moves_as_a_whole():
    plate, lamp, alpha = lamp_scene()
    assert 0.3 < alpha[lamp].mean() < 0.7
    glass = lamp.copy()
    glass[55:] = False
    result = WholeObjects(FakeSam(glass, lamp))(plate, alpha, None)
    assert result[35:75, 74:91].min() > 0.95  # разом зі склом, хоч воно саме по собі дальше
    assert result[~lamp].max() < 0.6 and result[:20].max() == 0


def test_protected_subject_is_never_changed():
    plate, lamp, alpha = lamp_scene()
    hand = np.zeros((H, W), bool)
    hand[50:60, 70:74] = True
    result = WholeObjects(FakeSam(lamp))(plate, alpha, hand)
    assert (result[hand] == alpha[hand]).all()


def test_table_crossing_the_border_is_not_an_object():
    depth = np.tile(np.linspace(0, 1, H, dtype=np.float32)[:, None], (1, W))
    plate = Plate(scene()[0], depth, np.ones((H, W), bool))
    alpha = (depth > 0.5).astype(np.float32)
    table = np.zeros((H, W), bool)
    table[40:80, 60:100] = True
    assert (WholeObjects(FakeSam(table))(plate, alpha, None) == alpha).all()


def test_no_questions_where_the_border_follows_a_depth_jump():
    _, depth = scene()
    assert cut_points((depth > 0.8).astype(np.float32), depth, np.ones((H, W), bool), 48) == []


def bar_scene(torn):
    """Стіна (ближня) і планка від неї; torn — планка віддаляється й переходить поріг 0.5."""
    depth = np.full((480, 640), 0.1, np.float32)
    depth[:, :160] = 0.8
    depth[235:246, 160:560] = np.linspace(0.8, 0.3, 400, dtype=np.float32) if torn else 0.8
    return depth, (depth > 0.5).astype(np.float32), np.ones(depth.shape, bool)


def test_torn_bar_goes_back_to_the_layer_with_its_other_half():
    depth, alpha, real = bar_scene(torn=True)
    assert alpha[240, 250] == 1 and alpha[240, 520] == 0  # поріг справді розірвав планку
    result = drop_cut_strips(alpha, depth, real)
    assert result[230:250, 180:].max() == 0
    assert result[:, :160].min() == 1  # стіна ціла


def test_whole_bar_stays():
    depth, alpha, real = bar_scene(torn=False)
    assert (drop_cut_strips(alpha, depth, real) == alpha).all()


def people_scene():
    """Бочка скраю (найближча), людина, друга людина далі; усе не торкається одне одного."""
    depth = np.full((240, 320), 0.05, np.float32)
    barrel, first, second = (np.zeros(depth.shape, bool) for _ in range(3))
    barrel[160:230, 5:55] = True
    first[80:230, 110:160] = True
    second[100:200, 220:250] = True
    for mask, level in ((barrel, 0.95), (first, 0.7), (second, 0.4)):
        depth[mask] = level
    plate = Plate(np.zeros((*depth.shape, 3), np.uint8), depth, np.ones(depth.shape, bool))
    return plate, barrel, first, second


def planes_for(*people):
    cutter = SubjectPlanes(FakeSam(*people))
    cutter.find = lambda plate: [np.where(p, 8, -8).astype(np.float32) for p in people]
    return cutter


def test_foreground_and_each_person_get_their_own_layer():
    plate, barrel, first, second = people_scene()
    cuts = planes_for(second, first).cut(plate)
    assert [c.name for c in cuts] == ["near", "front", "front2"]
    for cut, own in zip(cuts, (barrel, first, second)):
        assert cut.alpha[own].mean() > 0.9
        for other in (barrel, first, second):
            if other is not own:
                assert cut.alpha[other].max() < 0.1


def test_people_at_the_same_distance_share_a_layer():
    plate, barrel, first, second = people_scene()
    plate.depth[second] = 0.65
    assert [c.name for c in planes_for(second, first).cut(plate)] == ["near", "front"]


def test_thing_in_hands_moves_with_the_person():
    plate, _, first, _ = people_scene()
    held = np.zeros(first.shape, bool)
    held[150:200, 158:200] = True
    plate.depth[held] = 0.85
    front = next(c for c in planes_for(first).cut(plate) if c.name == "front")
    assert front.alpha[155:195, 165:195].min() > 0.9


def test_planes_are_taken_from_the_nearest():
    values = np.concatenate([np.full(500, v, np.float32) for v in (0.1, 0.3, 0.6, 0.9)])
    assert 0.6 < split_level(values, planes=4) <= 0.9
    assert split_level(values, planes=3) > 0.3


def test_extra_plane_needs_a_real_gap():
    rgb, stepped = scene()
    real = np.ones((H, W), bool)
    slope = np.tile(np.linspace(0, 1, H, dtype=np.float32)[:, None], (1, W))
    assert clean_border((stepped > 0.8).astype(np.float32), stepped, real) == 1
    assert clean_border((slope > 0.5).astype(np.float32), slope, real) == 0
    assert DepthSplit(clean=0.7).cut(Plate(rgb, stepped, real))
    assert DepthSplit(clean=0.7).cut(Plate(rgb, slope, real)) == []
    assert DepthSplit().cut(Plate(rgb, slope, real))  # fast ріже й похиле


def test_blob_without_real_pixels_is_dropped():
    alpha = np.zeros((H, W), np.float32)
    alpha[10:40, 10:40] = alpha[60:90, 60:90] = 1
    real = np.ones((H, W), bool)
    real[60:90, 60:90] = False
    result = drop_invented(alpha, real)
    assert result[20, 20] == 1 and result[60:90, 60:90].max() == 0


def test_speed_follows_real_distance_and_never_goes_backwards():
    assert parallax([0.0, 0.3, 0.9]) == [0.2, 0.6, 1.0]
    speeds = parallax([0.0, 0.1, 0.7, 0.68, 1.0])
    assert speeds[0] == 0.2 and speeds[-1] == 1.0
    assert all(a < b for a, b in zip(speeds, speeds[1:]))
    assert speeds[2] - speeds[1] > speeds[3] - speeds[2]


class FakeLama(torch.nn.Module):
    """Замість мережі зафарбовує все зеленим і запам'ятовує, що отримала."""

    def forward(self, image, mask):
        self.image, self.mask = image, mask
        return torch.zeros_like(image) + torch.tensor([0.0, 1.0, 0.0])[None, :, None, None]


def test_lama_paints_only_the_hole():
    rgb, depth = scene()
    filler = LamaFill(work_side=100)
    filler.__dict__["_model"] = fake = FakeLama()
    alpha = (depth > 0.8).astype(np.float32)
    plate = filler.fill(Plate(rgb, depth, np.ones((H, W), bool)), alpha)
    assert tuple(plate.rgb[70, 77]) == (0, 255, 0)
    assert (plate.rgb[:20] == rgb[:20]).all() and (plate.rgb[:, 130:] == rgb[:, 130:]).all()
    assert all(side % 8 == 0 for side in fake.image.shape[2:])
    assert plate.depth[70, 77] < 0.6  # глибину теж відновлено


def test_lama_network_accepts_any_size_divisible_by_8():
    with torch.inference_mode():
        out = BigLama().eval()(torch.rand(1, 3, 64, 96), torch.ones(1, 1, 64, 96))
    assert out.shape == (1, 3, 64, 96)


def test_split_level_avoids_cutting_an_object():
    rng = np.random.default_rng(0)
    far, lamp, near = (rng.normal(m, 0.01, n) for m, n in ((0.1, 5000), (0.42, 900), (0.8, 5000)))
    level = split_level(np.clip(np.concatenate([far, lamp, near]), 0, 1))
    share = (lamp > level).mean()
    assert share < 0.01 or share > 0.99  # уся лампа по один бік порога


def test_mask_gets_missing_part_but_not_the_background():
    depth = np.full((H, W), 0.1, np.float32)
    depth[30:90, 40:110] = 0.7
    base = np.full((H, W), -5, np.float32)
    base[30:90, 40:90] = 5
    wide = np.full((H, W), -5, np.float32)
    wide[30:90, 40:120] = 5  # ручка 90..110 на глибині чашки, далі вже фон
    result = complete(base, [wide], depth) > 0
    assert result[60, 100] and not result[60, 115]
    fragment = np.full((H, W), -5, np.float32)
    fragment[30:50, 40:110] = 5
    assert not (complete(base, [fragment], depth) > 0)[40, 100]


@pytest.mark.parametrize("motion", MOTIONS)
@pytest.mark.parametrize("parallax", [0.2, 0.6, 1.0])
@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1920)])
def test_photo_edge_never_enters_the_frame(motion, parallax, size):
    anim = Animation(*size, motion=motion, strength=0.1)
    start, end = layer_tween(anim, parallax)
    for t in np.linspace(0, 1, 21):
        x, y, scale = (start[k] + (end[k] - start[k]) * t for k in ("x", "y", "scale"))
        assert abs(x) <= (scale - 1) * size[0] / 2 + 0.2
        assert abs(y) <= (scale - 1) * size[1] / 2 + 0.2


def test_faint_layer_keeps_the_background_sharp():
    noise = np.random.default_rng(0).integers(0, 255, (H, W, 3), np.uint8)
    plate = Plate(noise, scene()[1], np.ones((H, W), bool))
    assert (FastFill().fill(plate, np.full((H, W), 0.3, np.float32)).rgb == noise).all()


def test_crop_keeps_the_head():
    # Квадратне фото в кадрі 16:9, людина на весь зріст: видно верх, а не живіт.
    top = photo_offset(1080, 1920, 0.05, 1.0, 0.08)
    assert 0 <= 0.05 * 1920 + top <= 1080 * 0.1
    # Невеликий об'єкт унизу стає по центру, наскільки дозволяє край фото.
    assert photo_offset(1080, 1920, 0.9, 1.0, 0.08) == 1080 - 1920
    assert photo_offset(1080, 1920, 0.4, 0.6, 0.08) == pytest.approx((1080 - 1920) / 2)


def test_split_folder_survives_a_broken_file(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(modes.MODES, "fast", fake_mode)
    photos = tmp_path / "мої фото"
    photos.mkdir()
    Image.fromarray(scene()[0]).save(photos / "дача.png")
    Image.fromarray(scene()[0]).save(photos / "дача.jpg")
    (photos / "биті дані.jpg").write_text("не фото")
    out = tmp_path / "out"
    assert cli.main(["split", str(photos), "-o", str(out)]) == 1
    assert "биті дані.jpg: ПОМИЛКА" in capsys.readouterr().err
    assert sorted(p.name for p in out.iterdir()) == ["дача_jpg", "дача_png"]

    folder = out / "дача_png"
    manifest = Manifest.read(folder)
    assert [layer.parallax for layer in manifest.layers] == [0.2, 0.6, 1.0]
    page = (folder / "index.html").read_text(encoding="utf-8")
    sources = re.findall(r'src="(assets/[^"]+)"', page)
    assert len(sources) == 3 and all((folder / s).is_file() for s in sources)

    assert cli.main(["animate", str(folder), "--size", "1080x1920", "--motion", "in"]) == 0
    assert 'data-width="1080"' in (folder / "index.html").read_text(encoding="utf-8")


def test_unknown_mode_is_explained(tmp_path):
    photo = tmp_path / "a.png"
    Image.fromarray(scene()[0]).save(photo)
    with pytest.raises(SystemExit, match="ultra.*fast, quality"):
        cli.main(["split", str(photo), "--mode", "ultra"])


def test_source_name_is_escaped(tmp_path):
    manifest = Manifest('<b>&".jpg', "fast", 10, 10, [])
    assert "<title>&lt;b&gt;&amp;" in write_composition(tmp_path, manifest, Animation()).read_text("utf-8")
