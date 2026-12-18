"""Application configuration defaults and path resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def find_project_root() -> Path:
    """Locate the repository root containing `configs/model_tiers.json`."""
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "configs" / "model_tiers.json").is_file():
            return parent
    return Path.cwd()


@dataclass
class AppConfig:
    """Central runtime configuration for Hive AI."""

    project_root: Path = field(default_factory=find_project_root)
    db_path: Path = field(init=False)
    datasets_dir: Path = field(init=False)
    runs_dir: Path = field(init=False)
    tiers_config_path: Path = field(init=False)
    user_agent: str = (
        "HiveAI/0.1 (Educational Research Scanner; +https://example.local/hive-ai)"
    )
    http_timeout: float = 15.0
    crawl_delay_seconds: float = 0.5
    ollama_base_url: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    openai_base_url: str = field(
        default_factory=lambda: os.environ.get("OPENAI_BASE_URL", "http://localhost:1234/v1")
    )

    def __post_init__(self) -> None:
        self.db_path = Path(
            os.environ.get("HIVE_AI_DB_PATH", self.project_root / "data" / "knowledge_base.db")
        )
        self.datasets_dir = Path(
            os.environ.get("HIVE_AI_DATASETS_DIR", self.project_root / "data" / "datasets")
        )
        self.runs_dir = Path(
            os.environ.get("HIVE_AI_RUNS_DIR", self.project_root / "runs")
        )
        self.tiers_config_path = Path(
            os.environ.get(
                "HIVE_AI_TIERS_CONFIG",
                self.project_root / "configs" / "model_tiers.json",
            )
        )
