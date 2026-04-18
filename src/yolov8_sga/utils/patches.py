"""
Optional runtime patches that improve compatibility between the custom
modules and specific Ultralytics 8.2.x internals. Import and call
`apply_all()` before building or loading a model if you hit
channel-tracking issues in parse_model.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def patch_checkpoint_loading() -> None:
    """
    Register custom modules with torch.serialization safe globals so that
    checkpoints containing these classes can be loaded under weights_only
    mode on newer PyTorch versions.
    """
    try:
        import torch.serialization as ts
        from yolov8_sga.models.modules import (
            GhostConv,
            GhostBottleneck,
            C2fGhost,
            SEAttention,
            CBAM,
            LSCDH,
            DepthwiseSeparableConv,
            DFL,
        )

        if hasattr(ts, "add_safe_globals"):
            ts.add_safe_globals(
                [GhostConv, GhostBottleneck, C2fGhost, SEAttention, CBAM,
                 LSCDH, DepthwiseSeparableConv, DFL]
            )
    except Exception as e:
        logger.debug("Checkpoint-loading patch not applied: %s", e)


def apply_all() -> None:
    patch_checkpoint_loading()