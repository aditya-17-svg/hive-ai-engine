"""Tests for hardware tier classification and 3-tier model registry."""

from __future__ import annotations

import unittest

from hive_ai.models.hardware import HardwareProfile, classify_tier
from hive_ai.models.registry import load_registry


class TestHardwareAndRegistry(unittest.TestCase):
    def test_classify_tier_boundaries(self) -> None:
        self.assertEqual(classify_tier(None), "cpu")
        self.assertEqual(classify_tier(0.0), "cpu")
        self.assertEqual(classify_tier(4.0), "cpu")
        self.assertEqual(classify_tier(6.0), "gpu-mid")
        self.assertEqual(classify_tier(8.0), "gpu-mid")
        self.assertEqual(classify_tier(12.0), "gpu-mid")
        self.assertEqual(classify_tier(15.0), "gpu-high")
        self.assertEqual(classify_tier(16.0), "gpu-high")
        self.assertEqual(classify_tier(24.0), "gpu-high")

    def test_registry_loads_all_three_tiers_and_models(self) -> None:
        registry = load_registry()
        tiers = registry.list_tiers()
        self.assertEqual([t.id for t in tiers], ["cpu", "gpu-mid", "gpu-high"])
        self.assertEqual(len(registry.list_all_model_ids()), 9)

        cpu_hw = HardwareProfile(
            os_name="Windows 11",
            cpu_cores=8,
            ram_gb=16.0,
            gpu_name=None,
            gpu_vram_gb=None,
            cuda_available=False,
            recommended_tier="cpu",
        )
        tier_spec, model_spec = registry.resolve(tier="auto", hardware=cpu_hw)
        self.assertEqual(tier_spec.id, "cpu")
        self.assertEqual(model_spec.id, "qwen2.5-0.5b")

        # Explicit model selection across tiers
        tier_high, model_14b = registry.resolve(tier="auto", model_id="qwen2.5-14b")
        self.assertEqual(tier_high.id, "gpu-high")
        self.assertEqual(model_14b.params_b, 14.0)

        # Unknown model raises informative ValueError
        with self.assertRaises(ValueError) as ctx:
            registry.resolve(model_id="nonexistent-model-xyz")
        self.assertIn("Available models", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
