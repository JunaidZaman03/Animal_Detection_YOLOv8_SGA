"""
Custom neural network modules for YOLOv8-SGA.

Implements:
  - GhostConv / GhostBottleneck / C2fGhost (Han et al., GhostNet, 2020)
  - SE Attention (Hu et al., Squeeze-and-Excitation, 2018)
  - CBAM (Woo et al., 2018)
  - LSCDH: Large Separable Convolution Detection Head
  - DFL: Distribution Focal Loss projection

All modules include a defensive list-unwrapping guard in __init__ because
Ultralytics' parse_model passes input channels wrapped in a list when they
are auto-calculated from previous layer outputs.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _unwrap(c):
    """Unwrap a potentially list-wrapped channel count from parse_model."""
    if isinstance(c, list):
        return c[0]
    return c


def _autopad(k, p=None):
    """Pad to preserve spatial dimensions for odd kernels."""
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


# =====================================================================
# Base convolution
# =====================================================================
class Conv(nn.Module):
    """Standard convolution + BN + SiLU."""

    default_act = nn.SiLU()

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        c1 = _unwrap(c1)
        self.conv = nn.Conv2d(
            c1, c2, k, s, _autopad(k, p), groups=g, dilation=d, bias=False
        )
        self.bn = nn.BatchNorm2d(c2)
        if act is True:
            self.act = self.default_act
        elif isinstance(act, nn.Module):
            self.act = act
        else:
            self.act = nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))


# =====================================================================
# Ghost modules
# =====================================================================
class GhostConv(nn.Module):
    """Ghost convolution: cheap feature generation via depthwise expansion."""

    def __init__(self, c1, c2, k=1, s=1, g=1, act=True):
        super().__init__()
        c1 = _unwrap(c1)
        c_ = c2 // 2
        self.cv1 = Conv(c1, c_, k, s, None, g, 1, act)
        self.cv2 = Conv(c_, c_, 5, 1, None, c_, 1, act)

    def forward(self, x):
        y = self.cv1(x)
        return torch.cat((y, self.cv2(y)), 1)


class GhostBottleneck(nn.Module):
    """Ghost bottleneck with optional stride and shortcut."""

    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        c1 = _unwrap(c1)
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),
            Conv(c_, c_, k, s, None, c_, 1, act=False) if s == 2 else nn.Identity(),
            GhostConv(c_, c2, 1, 1, act=False),
        )
        self.shortcut = (
            nn.Sequential(
                Conv(c1, c1, k, s, None, c1, 1, act=False),
                Conv(c1, c2, 1, 1, None, 1, 1, act=False),
            )
            if s == 2 or c1 != c2
            else nn.Identity()
        )

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


class C2fGhost(nn.Module):
    """CSP-style block using GhostBottleneck units."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c1 = _unwrap(c1)
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            GhostBottleneck(self.c, self.c, 3, 1) for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# =====================================================================
# Attention modules
# =====================================================================
class SEAttention(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, c1, c2=None, reduction=16):
        super().__init__()
        c1 = _unwrap(c1)
        c2 = c2 or c1
        hidden = max(c1 // reduction, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c1, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, c1, bias=False),
            nn.Sigmoid(),
        )
        self.project = (
            nn.Identity() if c2 == c1 else Conv(c1, c2, 1, 1)
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return self.project(x * y.expand_as(x))


class ChannelAttention(nn.Module):
    """CBAM channel sub-module."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        channels = _unwrap(channels)
        hidden = max(channels // reduction, 1)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sig = nn.Sigmoid()

    def forward(self, x):
        return x * self.sig(self.mlp(self.avg(x)) + self.mlp(self.max(x)))


class SpatialAttention(nn.Module):
    """CBAM spatial sub-module."""

    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7)
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sig(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, c1, c2=None, reduction=16, kernel_size=7):
        super().__init__()
        c1 = _unwrap(c1)
        c2 = c2 or c1
        self.channel = ChannelAttention(c1, reduction)
        self.spatial = SpatialAttention(kernel_size)
        self.project = (
            nn.Identity() if c2 == c1 else Conv(c1, c2, 1, 1)
        )

    def forward(self, x):
        x = self.channel(x)
        x = self.spatial(x)
        return self.project(x)


# =====================================================================
# Spatial pyramid pooling
# =====================================================================
class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast."""

    def __init__(self, c1, c2, k=5):
        super().__init__()
        c1 = _unwrap(c1)
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


# =====================================================================
# Detection head components
# =====================================================================
class DFL(nn.Module):
    """Distribution Focal Loss integral projection (Li et al., 2020)."""

    def __init__(self, c1=16):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        b, _, a = x.shape
        return self.conv(
            x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)
        ).view(b, 4, a)


class DepthwiseSeparableConv(nn.Module):
    """Large kernel depthwise separable convolution (used in LSCDH)."""

    def __init__(self, c1, c2, k=7, s=1, act=True):
        super().__init__()
        c1 = _unwrap(c1)
        self.dw = Conv(c1, c1, k, s, None, c1, 1, act)
        self.pw = Conv(c1, c2, 1, 1, None, 1, 1, act)

    def forward(self, x):
        return self.pw(self.dw(x))


class LSCDH(nn.Module):
    """
    Large Separable Convolution Detection Head.

    A lightweight anchor-free head that decouples classification and
    regression branches using depthwise separable convolutions with
    large kernels, reducing parameters while enlarging the effective
    receptive field.
    """

    dynamic = False
    export = False
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)

    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4
        self.stride = torch.zeros(self.nl)

        c2 = max(16, ch[0] // 4, self.reg_max * 4)
        c3 = max(ch[0], min(self.nc, 100))

        self.cv_reg = nn.ModuleList(
            nn.Sequential(
                DepthwiseSeparableConv(c, c2, k=7),
                DepthwiseSeparableConv(c2, c2, k=7),
                nn.Conv2d(c2, 4 * self.reg_max, 1),
            )
            for c in ch
        )
        self.cv_cls = nn.ModuleList(
            nn.Sequential(
                DepthwiseSeparableConv(c, c3, k=7),
                DepthwiseSeparableConv(c3, c3, k=7),
                nn.Conv2d(c3, self.nc, 1),
            )
            for c in ch
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        shape = x[0].shape
        for i in range(self.nl):
            x[i] = torch.cat((self.cv_reg[i](x[i]), self.cv_cls[i](x[i])), 1)
        if self.training:
            return x
        from ultralytics.utils.tal import make_anchors

        anchors, strides = (
            x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5)
        )
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)
        dbox = self._dist2bbox(self.dfl(box), anchors.unsqueeze(0), xywh=True, dim=1) * strides
        y = torch.cat((dbox, cls.sigmoid()), 1)
        return y if self.export else (y, x)

    @staticmethod
    def _dist2bbox(distance, anchor_points, xywh=True, dim=-1):
        lt, rb = distance.chunk(2, dim)
        x1y1 = anchor_points - lt
        x2y2 = anchor_points + rb
        if xywh:
            c_xy = (x1y1 + x2y2) / 2
            wh = x2y2 - x1y1
            return torch.cat((c_xy, wh), dim)
        return torch.cat((x1y1, x2y2), dim)

    def bias_init(self):
        for a, b, s in zip(self.cv_reg, self.cv_cls, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[: self.nc] = math.log(5 / self.nc / (640 / s) ** 2)