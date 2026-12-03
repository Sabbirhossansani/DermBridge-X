"""DermBridge-X: Physics-Guided Evidential Multimodal Skin Lesion Triage."""

from dermbridge_x.losses import CLASS_SEVERITY, MILK10K_CLASSES, multi_opinion_ds_fusion
from dermbridge_x.model import (
    CLASS_DISPLAY_NAMES,
    DIAGNOSTIC_CONCEPT_NAMES,
    DermBridgeV2Cfg,
    DermBridgeXV2,
    load_dermbridge_x,
)
from dermbridge_x.predict import DermBridgeXPredictor
from dermbridge_x.preprocessing import DermNormPhys, DermPhysDescriptors
from dermbridge_x.xai import render_saliency_overlay, spatial_eigencam

__version__ = "1.0.0"

__all__ = [
    "CLASS_DISPLAY_NAMES",
    "CLASS_SEVERITY",
    "DIAGNOSTIC_CONCEPT_NAMES",
    "DermBridgeV2Cfg",
    "DermBridgeXPredictor",
    "DermBridgeXV2",
    "DermNormPhys",
    "DermPhysDescriptors",
    "MILK10K_CLASSES",
    "load_dermbridge_x",
    "multi_opinion_ds_fusion",
    "render_saliency_overlay",
    "spatial_eigencam",
]
