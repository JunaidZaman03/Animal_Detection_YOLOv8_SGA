"""Smoke tests for custom modules and model building."""

from __future__ import annotations

import os
import pytest
import torch


def test_conv_forward():
    from yolov8_sga.models.modules import Conv

    m = Conv(3, 16, k=3, s=1)
    x = torch.randn(1, 3, 64, 64)
    y = m(x)
    assert y.shape == (1, 16, 64, 64)


def test_ghost_conv_forward():
    from yolov8_sga.models.modules import GhostConv

    m = GhostConv(32, 64, k=1, s=1)
    x = torch.randn(1, 32, 32, 32)
    y = m(x)
    assert y.shape == (1, 64, 32, 32)


def test_c2f_ghost_forward():
    from yolov8_sga.models.modules import C2fGhost

    m = C2fGhost(64, 64, n=2, shortcut=True)
    x = torch.randn(1, 64, 32, 32)
    y = m(x)
    assert y.shape == (1, 64, 32, 32)


def test_se_attention_forward():
    from yolov8_sga.models.modules import SEAttention

    m = SEAttention(128)
    x = torch.randn(1, 128, 16, 16)
    y = m(x)
    assert y.shape == (1, 128, 16, 16)


def test_cbam_forward():
    from yolov8_sga.models.modules import CBAM

    m = CBAM(64)
    x = torch.randn(1, 64, 16, 16)
    y = m(x)
    assert y.shape == (1, 64, 16, 16)


def test_sppf_forward():
    from yolov8_sga.models.modules import SPPF

    m = SPPF(128, 128)
    x = torch.randn(1, 128, 20, 20)
    y = m(x)
    assert y.shape == (1, 128, 20, 20)


def test_list_channel_unwrap():
    """parse_model passes in-channels as a list; our modules must handle it."""
    from yolov8_sga.models.modules import Conv, GhostConv, C2fGhost, SEAttention, CBAM

    for cls in (Conv, GhostConv, SEAttention, CBAM):
        m = cls([16], 16)
        assert m is not None

    m = C2fGhost([32], 32, n=1)
    assert m is not None


def test_registry_idempotent():
    from yolov8_sga.models.registry import register_custom_modules

    register_custom_modules()
    register_custom_modules()  # second call must not raise


@pytest.mark.skipif(
    "SKIP_MODEL_BUILD" in os.environ,
    reason="Set SKIP_MODEL_BUILD=1 to skip full model construction.",
)
def test_model_builds_from_yaml():
    """Full architecture should construct and run one forward pass."""
    from yolov8_sga.models.parser import build_model

    cfg_path = os.path.join("configs", "yolov8_sga.yaml")
    if not os.path.exists(cfg_path):
        pytest.skip(f"Model config not found at {cfg_path}")
    model = build_model(cfg_path, nc=6, verbose=False)
    model.eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = model(x)
    assert out is not None