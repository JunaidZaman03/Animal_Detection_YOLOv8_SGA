"""YOLOv8-SGA: Lightweight Animal Detection with SE Attention, GhostNet, and LSCDH."""

from yolov8_sga.models.registry import register_custom_modules

__version__ = "1.0.0"
__author__ = "Junaid Zaman"

# Register custom modules with Ultralytics on package import
register_custom_modules()