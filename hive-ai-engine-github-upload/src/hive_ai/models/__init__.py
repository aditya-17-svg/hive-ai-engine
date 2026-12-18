"""Hardware detection, tier registry, inference backends, and fine-tuning."""

from hive_ai.models.hardware import HardwareProfile, classify_tier, detect_hardware
from hive_ai.models.registry import ModelRegistry, ModelSpec, TierSpec, load_registry

__all__ = [
    "HardwareProfile",
    "ModelRegistry",
    "ModelSpec",
    "TierSpec",
    "classify_tier",
    "detect_hardware",
    "load_registry",
]
