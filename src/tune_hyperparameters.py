"""Tune clustering hyperparameters using the project configuration."""

from __future__ import annotations

import itertools
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.metrics.pairwise import cosine_distances

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config
from src.data_loader import load_news_data
from src.embedder import generate_or_load_embeddings


def compute_time_decay_distance_matrix(
    embeddings: np.ndarray,
    dates: pd.Series,
    alpha: float,
    tau_days: float,
) -> np.ndarray:
    """Blend cosine distance with a temporal decay penalty."""
    text_dist = cosine_distances(embeddings)
    date_values = pd.to_datetime(dates).values.astype("datetime64[D]").astype(float)
    date_diff_matrix = np.abs(date_values[:, None] - date_values[None, :])
    time_penalty = 1.0 - np.exp(-date_diff_matrix / tau_days)
    hybrid_dist = (1.0 - alpha) * text_dist + alpha * time_penalty
    np.fill_diagonal(hybrid_dist, 0.0)
    return np.clip(hybrid_dist, 0.0, 1.0)


def evaluate_param_combination(
    distance_threshold: float,
    alpha: float,
    tau_days: float,
    dist_matrix_cache: Dict[Tuple[float, float], np.ndarray],
    embeddings: np.ndarray,
    dates: pd.Series,
    embedding_model: str,
) -> Optional[Dict[str, Any]]:
    """Score one hyperparameter combination and return the best quality summary."""
    cache_key = (alpha, tau_days)
    if cache_key not in dist_matrix_cache:
        dist_matrix_cache[cache_key] = compute_time_decay_distance_matrix(
            embeddings=embeddings,
            dates=dates,
            alpha=alpha,
            tau_days=tau_days,
        )

    dist_matrix = dist_matrix_cache[cache_key]
    try:
        model = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="precomputed",
            linkage="average",
        )
        labels = model.fit_predict(dist_matrix)
        unique_labels = np.unique(labels)
        n_clusters = len(unique_labels)
        total_articles = len(embeddings)

        if n_clusters <= 5 or n_clusters >= total_articles - 100:
            return None

        counts = pd.Series(labels).value_counts()
        singleton_ratio = float((counts == 1).sum() / n_clusters)
        avg_size = float(counts.mean())

        silhouette = float(silhouette_score(dist_matrix, labels, metric="precomputed"))
        davies_bouldin = float(davies_bouldin_score(embeddings, labels))

        penalty = 0.0 if singleton_ratio <= 0.5 else (singleton_ratio - 0.5) * 2.0
        score = silhouette - (0.1 * davies_bouldin) - penalty

        return {
            "embedding_model": embedding_model,
            "metric": "cosine",
            "distance_threshold": distance_threshold,
            "linkage": "average",
            "alpha": alpha,
            "tau_days": tau_days,
            "discovered_clusters": n_clusters,
            "silhouette_score": silhouette,
            "davies_bouldin_score": davies_bouldin,
            "singleton_ratio": singleton_ratio,
            "avg_cluster_size": avg_size,
            "composite_score": score,
        }
    except Exception:
        return None


def tune_year(target_year: int = None) -> None:
    """Search the configured parameter grid for strong clustering settings for one year."""
    target_year = target_year if target_year is not None else config.pipeline.default_target_year
    logger.info("%s", "=" * 72)
    logger.info("TUNING HYPERPARAMETERS FOR YEAR %s", target_year)
    logger.info("%s", "=" * 72)

    df = load_news_data(file_path=config.data.raw_data_path, target_year=target_year)
    if df is None or df.empty:
        logger.error("DataFrame loaded as None or empty.")
        return

    embedding_cache_path = os.path.join(config.artifacts.embeddings_dir, f"embeddings_{target_year}.npy")
    embeddings = generate_or_load_embeddings(
        texts=df["full_content"].tolist(),
        save_path=embedding_cache_path,
    )

    embedding_model = config.get_hyperparameter(
        "embedding_model",
        fallback=config.model.sentence_transformer_model,
    )

    thresholds = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    alphas = [0.20, 0.30]
    taus = [7.0, 14.0]
    combinations = list(itertools.product(thresholds, alphas, taus))

    dist_matrix_cache: Dict[Tuple[float, float], np.ndarray] = {}
    for alpha, tau_days in itertools.product(alphas, taus):
        dist_matrix_cache[(alpha, tau_days)] = compute_time_decay_distance_matrix(
            embeddings=embeddings,
            dates=df["date"],
            alpha=alpha,
            tau_days=tau_days,
        )

    results = []
    for threshold, alpha, tau_days in combinations:
        result = evaluate_param_combination(
            distance_threshold=threshold,
            alpha=alpha,
            tau_days=tau_days,
            dist_matrix_cache=dist_matrix_cache,
            embeddings=embeddings,
            dates=df["date"],
            embedding_model=embedding_model,
        )
        if result is not None:
            results.append(result)

    if not results:
        logger.error("No valid parameter combinations found.")
        return

    best_params = max(results, key=lambda item: item["composite_score"])
    logger.info(json.dumps(best_params, indent=4))

    output_dir = os.path.dirname(config.artifacts.hyperparameters_json)
    os.makedirs(output_dir, exist_ok=True)
    with open(config.artifacts.hyperparameters_json, "w", encoding="utf-8") as file:
        json.dump(best_params, file, indent=4)

    logger.info("Saved optimal parameters to %s", config.artifacts.hyperparameters_json)


if __name__ == "__main__":
    tune_year()