"""Central configuration manager for the news clustering project."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ProjectConfig:
    name: str
    version: str
    target_years: List[int] = field(default_factory=lambda: [2022])


@dataclass(slots=True)
class DataConfig:
    raw_data_path: str
    processed_dir: str
    embeddings_dir: str


@dataclass(slots=True)
class ArtifactsConfig:
    models_dir: str
    embeddings_dir: str = "artifacts/embeddings"
    data_dir: str = "artifacts/data"
    hyperparameters_dir: str = "artifacts/hyperparameters"
    hyperparameters_json: str = "artifacts/hyperparameters/best_hyperparameters.json"


@dataclass(slots=True)
class UIConfig:
    page_title: str = "AI News Event Tracker"
    page_icon: str = "📰"
    layout: str = "wide"
    initial_sidebar_state: str = "expanded"
    dashboard_title: str = "📰 AI News Event Tracker & Evolution Timeline"
    dashboard_caption: str = (
        "Discovering, grouping, and tracking evolving real-world news stories using "
        "Transformer Embeddings & Hierarchical Agglomerative Clustering."
    )
    welcome_title: str = "NewsPulse Intelligence Platform"
    welcome_subtitle: str = "Dynamic Story Arc & Event Evolution Tracking"
    welcome_description: str = (
        "Analyzing multi-article news coverage, mapping temporal event dynamics, and "
        "grouping interconnected global story chains in real time."
    )
    system_architecture_title: str = "⚡ System Architecture & Technology Stack"


@dataclass(slots=True)
class DefaultClusteringConfig:
    embedding_model: str
    metric: str
    linkage: str
    distance_threshold: float


@dataclass(slots=True)
class ModelConfig:
    sentence_transformer_model: str
    batch_size: int
    normalize_embeddings: bool


@dataclass(slots=True)
class ClusteringConfig:
    linkage: str
    metric: str
    distance_threshold: float
    top_keywords_per_cluster: int


@dataclass(slots=True)
class PipelineConfig:
    default_target_year: int = 2022
    time_decay_alpha: float = 0.35
    time_decay_tau_days: float = 7.0


@dataclass(slots=True)
class ExportsConfig:
    save_local_csv: bool


@dataclass(slots=True)
class HuggingFaceConfig:
    repo_id: str = "Chandan-Reddy/news-event-clustering-artifacts"
    repo_type: str = "model"
    token_env_var: str = "HF_TOKEN"


def _default_config_path() -> str:
    """Return the project config path regardless of the current working directory."""
    root = Path(__file__).resolve().parent
    candidates = [
        Path("config.yaml"),
        root / "config.yaml",
        root / "src" / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(root / "config.yaml")


class Config:
    """Load and expose the project configuration from the central YAML file."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = Path(config_path).expanduser().resolve()
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file missing at: {self.config_path}")

        self.base_dir = self.config_path.parent
        with open(self.config_path, "r", encoding="utf-8") as file:
            raw_config = yaml.safe_load(file) or {}

        project_section = raw_config.get("project", {})
        data_section = raw_config.get("data", {})
        artifacts_section = raw_config.get("artifacts", {})
        ui_section = raw_config.get("ui", {})
        pipeline_section = raw_config.get("pipeline", {})
        huggingface_section = raw_config.get("huggingface", {})

        self.project = ProjectConfig(**project_section)
        self.data = DataConfig(**self._resolve_paths(data_section))
        self.artifacts = ArtifactsConfig(**self._resolve_paths(artifacts_section, is_artifact=True))
        self.ui = UIConfig(**ui_section)
        self.pipeline = PipelineConfig(**pipeline_section)
        self.default_clustering = DefaultClusteringConfig(**raw_config.get("default_clustering", {}))
        self.model = ModelConfig(**raw_config.get("model", {}))
        self.clustering = ClusteringConfig(**raw_config.get("clustering", {}))
        self.exports = ExportsConfig(**raw_config.get("exports", {}))
        self.huggingface = HuggingFaceConfig(**huggingface_section)

        for folder in (
            self.data.processed_dir,
            self.data.embeddings_dir,
            self.artifacts.models_dir,
            self.artifacts.hyperparameters_dir,
        ):
            os.makedirs(folder, exist_ok=True)

        self.hyperparameters = self._resolve_hyperparameters()

    def resolve_path(self, value: str) -> str:
        """Resolve a config path relative to the project root when needed."""
        if not value:
            return str(self.base_dir)
        path_value = Path(value).expanduser()
        return str(path_value if path_value.is_absolute() else (self.base_dir / path_value).resolve())

    def _resolve_paths(self, config_section: Dict[str, Any], is_artifact: bool = False) -> Dict[str, Any]:
        resolved: Dict[str, Any] = {}
        for key, value in config_section.items():
            if not isinstance(value, str):
                resolved[key] = value
                continue
            resolved[key] = self.resolve_path(value)
        return resolved

    def _resolve_hyperparameters(self) -> Dict[str, Any]:
        """Load tuned hyperparameters from disk when available; otherwise fall back to YAML defaults."""
        json_path = self.artifacts.hyperparameters_json
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as file:
                    params = json.load(file)
                required_keys = {"embedding_model", "metric", "linkage", "distance_threshold"}
                if required_keys.issubset(params.keys()):
                    logger.info("Loaded tuned hyperparameters from %s", json_path)
                    return params
                logger.warning("JSON missing required keys. Using config.yaml defaults.")
            except Exception as exc:  # pragma: no cover - diagnostic only
                logger.warning("Read error (%s). Using config.yaml defaults.", exc)

        logger.info("Using default_clustering parameters from config.yaml.")
        return {
            "embedding_model": self.default_clustering.embedding_model,
            "metric": self.default_clustering.metric,
            "linkage": self.default_clustering.linkage,
            "distance_threshold": float(self.default_clustering.distance_threshold),
        }

    def get_hyperparameter(self, key: str, fallback: Any = None) -> Any:
        """Return a requested hyperparameter or the safe fallback value."""
        return self.hyperparameters.get(key, fallback)


config = Config(_default_config_path())
__all__ = ["Config", "config"]
