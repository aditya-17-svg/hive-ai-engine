"""Registry for the 3 hardware-adaptive model tiers and selectable open-weight models."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from hive_ai.config import AppConfig
from hive_ai.models.hardware import HardwareProfile, detect_hardware


class RetrievalProfile(BaseModel):
    """Retrieval budget tuned to the tier's context and latency limits."""

    top_k: int
    max_context_chars: int
    recommended_embedder: str


class TrainingProfile(BaseModel):
    """LoRA / QLoRA fine-tuning hyperparameters for a given hardware tier."""

    method: str
    load_in_4bit: bool
    bf16: bool
    fp16: bool
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    max_seq_length: int
    batch_size: int
    grad_accum_steps: int
    learning_rate: float
    num_epochs: int
    gradient_checkpointing: bool


class ModelSpec(BaseModel):
    """Metadata and identifiers for one selectable model inside a tier."""

    id: str
    display_name: str
    hf_repo: str
    ollama_tag: str
    params_b: float
    est_vram_gb: float
    quality_rating: int
    speed_rating: int
    notes: str = ""


class TierSpec(BaseModel):
    """Complete definition of a hardware tier and its supported models."""

    id: str
    name: str
    hardware_requirement: str
    min_vram_gb: float
    max_vram_gb: float
    performance_summary: str
    retrieval: RetrievalProfile
    training: TrainingProfile
    default_model: str
    models: list[ModelSpec]

    def get_model(self, model_id: str | None = None) -> ModelSpec:
        """Return the requested model in this tier, or its default model."""
        target = model_id or self.default_model
        for model in self.models:
            if model.id == target or model.ollama_tag == target or model.hf_repo == target:
                return model
        available = ", ".join(m.id for m in self.models)
        raise ValueError(
            f"Model '{target}' is not in tier '{self.id}'. Available models: {available}"
        )


class ModelRegistry:
    """Loaded catalog of all 3 tiers and all selectable models."""

    def __init__(self, tiers: list[TierSpec]) -> None:
        self._tiers = {tier.id: tier for tier in tiers}
        self._order = [tier.id for tier in tiers]

    def list_tiers(self) -> list[TierSpec]:
        return [self._tiers[tid] for tid in self._order]

    def list_all_model_ids(self) -> list[str]:
        return [m.id for t in self.list_tiers() for m in t.models]

    def get_tier(self, tier_id: str) -> TierSpec:
        if tier_id not in self._tiers:
            valid = ", ".join(self._order)
            raise ValueError(f"Unknown tier '{tier_id}'. Valid tiers: {valid}")
        return self._tiers[tier_id]

    def find_model(self, model_id: str) -> tuple[TierSpec, ModelSpec] | None:
        """Locate a model by ID, Ollama tag, or HuggingFace repo across all tiers."""
        for tier in self.list_tiers():
            for model in tier.models:
                if model_id in (model.id, model.ollama_tag, model.hf_repo):
                    return tier, model
        return None

    def resolve(
        self,
        tier: str = "auto",
        model_id: str | None = None,
        hardware: HardwareProfile | None = None,
    ) -> tuple[TierSpec, ModelSpec]:
        """Resolve a (TierSpec, ModelSpec) pair from explicit flags or detected hardware."""
        if model_id:
            found = self.find_model(model_id)
            if found is None:
                available = ", ".join(self.list_all_model_ids())
                raise ValueError(
                    f"Unknown model '{model_id}'. Available models: {available}"
                )
            matched_tier, matched_model = found
            if tier != "auto":
                chosen_tier = self.get_tier(tier)
                return chosen_tier, matched_model
            return matched_tier, matched_model

        if tier == "auto":
            hw = hardware or detect_hardware()
            tier_spec = self.get_tier(hw.recommended_tier)
        else:
            tier_spec = self.get_tier(tier)

        return tier_spec, tier_spec.get_model(None)


def load_registry(config_path: Path | None = None) -> ModelRegistry:
    """Load the 3-tier model catalog from JSON."""
    path = config_path or AppConfig().tiers_config_path
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    tiers = [TierSpec.model_validate(item) for item in payload["tiers"]]
    return ModelRegistry(tiers)
