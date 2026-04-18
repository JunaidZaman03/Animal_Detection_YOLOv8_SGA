"""Register custom modules with Ultralytics' module registry."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_REGISTERED = False


def register_custom_modules() -> None:
    """
    Inject YOLOv8-SGA custom modules into Ultralytics namespaces so that
    `parse_model` can resolve them by name from YAML definitions.

    Idempotent: safe to call multiple times.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    try:
        from ultralytics.nn import modules as ult_modules
        from ultralytics.nn import tasks as ult_tasks
    except ImportError as e:
        raise ImportError(
            "Ultralytics is required. Install with `pip install ultralytics==8.2.103`."
        ) from e

    from yolov8_sga.models.modules import (
        Conv,
        GhostConv,
        GhostBottleneck,
        C2fGhost,
        SEAttention,
        CBAM,
        SPPF,
        LSCDH,
    )

    custom_modules = {
        "GhostConv": GhostConv,
        "GhostBottleneck": GhostBottleneck,
        "C2fGhost": C2fGhost,
        "SEAttention": SEAttention,
        "CBAM": CBAM,
        "LSCDH": LSCDH,
    }

    # Attach to both the modules sub-package and the tasks namespace used
    # by parse_model's globals() lookup.
    for name, cls in custom_modules.items():
        setattr(ult_modules, name, cls)
        setattr(ult_tasks, name, cls)
        if hasattr(ult_modules, "__all__") and name not in ult_modules.__all__:
            ult_modules.__all__.append(name)

    _REGISTERED = True
    logger.debug("Registered custom modules: %s", list(custom_modules.keys()))