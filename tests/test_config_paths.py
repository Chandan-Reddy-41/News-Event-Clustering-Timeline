from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import Config


def test_config_resolves_paths_relative_to_config_file(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
project:
  name: "Test Project"
  version: "1.0.0"
  target_years: [2022]

data:
  raw_data_path: "data/raw/News_Category_Dataset_v3.json"
  processed_dir: "data/processed"
  embeddings_dir: "data/embeddings"

artifacts:
  models_dir: "artifacts/models_joblib"
  hyperparameters_dir: "artifacts/hyperparameters"
  hyperparameters_json: "artifacts/hyperparameters/best_hyperparameters.json"

default_clustering:
  embedding_model: "all-MiniLM-L6-v2"
  metric: "cosine"
  linkage: "average"
  distance_threshold: 0.55

model:
  sentence_transformer_model: "all-MiniLM-L6-v2"
  batch_size: 32
  normalize_embeddings: true

clustering:
  linkage: "average"
  metric: "cosine"
  distance_threshold: 1.0
  top_keywords_per_cluster: 5

exports:
  save_local_csv: true
        """,
        encoding="utf-8",
    )

    config = Config(str(config_path))

    assert str(config.data.raw_data_path).startswith(str(tmp_path))
    assert str(config.artifacts.models_dir).startswith(str(tmp_path))
    assert str(config.artifacts.hyperparameters_json).startswith(str(tmp_path))
