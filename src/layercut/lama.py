"""LaMa (Suvorov et al., 2021): домальовує велику дірку з текстурою, а не плямою.

Мережу big-lama відтворено тут за https://github.com/advimman/lama (Apache 2.0): оригінал
поширюється як TorchScript, а нові версії PyTorch його не завантажують. Імена модулів
збігаються з іменами у файлі ваг, тому ваги завантажуються без перетворень.
"""

from __future__ import annotations

from functools import cached_property

import cv2
import numpy as np
import torch
from torch import nn

from .classic import FastFill
from .device import pick_device
from .imaging import scaled


class _FourierUnit(nn.Module):
    """Згортка в частотній області: бачить увесь кадр одразу, тому тримає візерунок."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv_layer = nn.Conv2d(channels * 2, channels * 2, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        spec = torch.fft.rfftn(x, dim=(-2, -1), norm="ortho")
        spec = torch.stack((spec.real, spec.imag), dim=2).flatten(1, 2)
        spec = torch.relu(self.bn(self.conv_layer(spec))).unflatten(1, (c, 2))
        spec = torch.complex(spec[:, :, 0].contiguous(), spec[:, :, 1].contiguous())
        return torch.fft.irfftn(spec, s=(h, w), dim=(-2, -1), norm="ortho")


class _SpectralTransform(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        half = channels // 2
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, half, 1, bias=False), nn.BatchNorm2d(half), nn.ReLU()
        )
        self.fu = _FourierUnit(half)
        self.conv2 = nn.Conv2d(half, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(x + self.fu(x))


class _FFC(nn.Module):
    """Згортка з двома гілками: локальною (l) та глобальною (g)."""

    def __init__(self, in_l: int, in_g: int, out_l: int, out_g: int, kernel: int, stride: int, pad: int):
        super().__init__()

        def conv(a: int, b: int) -> nn.Conv2d:
            return nn.Conv2d(a, b, kernel, stride, pad, bias=False, padding_mode="reflect")

        self.convl2l = conv(in_l, out_l)
        self.convl2g = conv(in_l, out_g) if out_g else None
        self.convg2l = conv(in_g, out_l) if in_g else None
        self.convg2g = _SpectralTransform(in_g) if in_g and out_g else None

    def forward(self, l: torch.Tensor, g: torch.Tensor | None):
        out_l = self.convl2l(l)
        if self.convg2l is not None:
            out_l = out_l + self.convg2l(g)
        out_g = None
        if self.convl2g is not None:
            out_g = self.convl2g(l)
            if self.convg2g is not None:
                out_g = out_g + self.convg2g(g)
        return out_l, out_g


class _FFCBlock(nn.Module):
    def __init__(self, in_l, in_g, out_l, out_g, kernel=3, stride=1, pad=1):
        super().__init__()
        self.ffc = _FFC(in_l, in_g, out_l, out_g, kernel, stride, pad)
        self.bn_l = nn.BatchNorm2d(out_l)
        self.bn_g = nn.BatchNorm2d(out_g) if out_g else None

    def forward(self, x):
        l, g = self.ffc(*x)
        return torch.relu(self.bn_l(l)), None if g is None else torch.relu(self.bn_g(g))


class _ResBlock(nn.Module):
    def __init__(self, local: int, glob: int):
        super().__init__()
        self.conv1 = _FFCBlock(local, glob, local, glob)
        self.conv2 = _FFCBlock(local, glob, local, glob)

    def forward(self, x):
        l, g = self.conv2(self.conv1(x))
        return x[0] + l, x[1] + g


class _Split(nn.Module):
    def __init__(self, pad: int):
        super().__init__()
        self.pad = nn.ReflectionPad2d(pad)

    def forward(self, x):
        return self.pad(x), None


class _Concat(nn.Module):
    def forward(self, x):
        return torch.cat(x, dim=1)


class BigLama(nn.Module):
    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = [
            _Split(3),
            _FFCBlock(4, 0, 64, 0, kernel=7, pad=0),
            _FFCBlock(64, 0, 128, 0, stride=2),
            _FFCBlock(128, 0, 256, 0, stride=2),
            _FFCBlock(256, 0, 128, 384, stride=2),
            *(_ResBlock(128, 384) for _ in range(18)),
            _Concat(),
        ]
        for c in (512, 256, 128):
            up = nn.ConvTranspose2d(c, c // 2, 3, stride=2, padding=1, output_padding=1)
            layers += [up, nn.BatchNorm2d(c // 2), nn.ReLU()]
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7), nn.Sigmoid()]
        self.model = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """image N×3×H×W у 0..1, mask N×1×H×W (1 = дірка); H і W кратні 8."""
        return self.model(torch.cat([image * (1 - mask), mask], dim=1))


class LamaFill(FastFill):
    """Колір домальовує LaMa, глибину — так само, як у FastFill: їй текстура не потрібна."""

    REPO = "biali/big-lama"
    REVISION = "7c08f99e50637330f0f30170b76799214b0381ad"

    # 1024 — найкращий розмір: на 1672 px LaMa втричі повільніша, а великі дірки темніють,
    # бо мережа вчилася на менших зображеннях.
    def __init__(self, work_side: int = 1024):
        self.work_side = work_side
        self.device = pick_device()

    @cached_property
    def _model(self) -> BigLama:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        weights = load_file(hf_hub_download(self.REPO, "big-lama.safetensors", revision=self.REVISION))
        model = BigLama()
        model.load_state_dict({k.removeprefix("generator."): v for k, v in weights.items()})
        return model.to(self.device).eval()

    @torch.inference_mode()
    def paint(self, rgb: np.ndarray, hole: np.ndarray) -> np.ndarray:
        h, w = hole.shape
        size = tuple(max(16, round(v / 8) * 8) for v in scaled(hole.shape, self.work_side))
        small = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(hole.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0
        if mask.all():
            return rgb.astype(np.float32)
        image = torch.from_numpy(small).permute(2, 0, 1)[None].to(self.device).float() / 255
        out = self._model(image, torch.from_numpy(mask)[None, None].to(self.device).float())
        out = out[0].permute(1, 2, 0).cpu().numpy() * 255
        return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
