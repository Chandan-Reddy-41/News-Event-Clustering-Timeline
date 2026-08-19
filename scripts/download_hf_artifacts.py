"""Download prebuilt dashboard artifacts from a Hugging Face model repo."""

from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "Chandan-Reddy/news-event-clustering-artifacts"
FILES = [
    "model_2018.joblib",
    "model_2019.joblib",
    "model_2020.joblib",
    "model_2021.joblib",
    "model_2022.joblib",
    "metrics_2018.json",
    "metrics_2019.json",
    "metrics_2020.json",
    "metrics_2021.json",
    "metrics_2022.json",
]


def download_artifacts(
    repo_id: str = REPO_ID,
    target_dir: str = "artifacts/models_joblib",
    token: str | None = None,
) -> list[str]:
    """Download final dashboard artifacts into the local project cache."""
    destination = Path(target_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    downloaded: list[str] = []
    for filename in FILES:
        local_path = hf_hub_download(
            repo_id=repo_id,
            repo_type="model",
            filename=filename,
            token=token,
        )
        final_path = destination / filename
        final_path.write_bytes(Path(local_path).read_bytes())
        downloaded.append(str(final_path))

    return downloaded


if __name__ == "__main__":
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    for path in download_artifacts(token=token):
        print(f"Downloaded artifact: {path}")
