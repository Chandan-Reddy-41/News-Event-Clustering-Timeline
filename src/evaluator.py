"""
Module: src/evaluator.py
Description: Evaluates clustering quality (Time-Aware Silhouette Score, Davies-Bouldin Index, 
             Event Spans, and Singleton Ratios) and exports diagnostic evaluation artifacts.
"""

import json
import logging
import os
from typing import Optional, cast

import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.metrics.pairwise import cosine_distances

logger = logging.getLogger(__name__)


def compute_clustering_metrics(
    embeddings: np.ndarray, 
    df: pd.DataFrame, 
    alpha: float = 0.35, 
    tau_days: float = 7.0,
    distance_matrix: Optional[np.ndarray] = None
) -> dict:
    """
    Computes mathematical and domain-specific evaluation metrics for time-aware event clustering.
    
    Args:
        embeddings: Matrix of dense article vector embeddings (N, D)
        df: DataFrame containing 'cluster' labels and 'date' datetimes
        alpha: Weight penalty factor for time difference used during clustering
        tau_days: Time scale parameter in days controlling temporal decay
        distance_matrix: Optional precomputed hybrid distance matrix
    """
    labels: np.ndarray = df['cluster'].to_numpy()
    n_samples = len(labels)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    # 1. Edge case handling (e.g., single cluster or N singletons)
    if n_clusters <= 1 or n_clusters >= n_samples:
        return {
            "silhouette": 0.0,
            "davies_bouldin": 0.0,
            "n_clusters": int(n_clusters),
            "multi_article_clusters": 0,
            "singletons": int(n_samples),
            "singleton_ratio": 1.0,
            "avg_cluster_span_days": 0.0
        }

    # 2. Subsample for large datasets (>8,000 samples) to prevent memory bottlenecks
    date_series = cast(pd.Series, df['date'])
    if n_samples > 8000:
        sample_indices = np.random.choice(n_samples, size=8000, replace=False)
        sub_embeddings = embeddings[sample_indices]
        sub_dates = date_series.iloc[sample_indices]
        sub_labels = labels[sample_indices]
    else:
        sub_embeddings = embeddings
        sub_dates = date_series
        sub_labels = labels

    # 3. Reconstruct or use Hybrid Distance Matrix for Evaluation
    if distance_matrix is not None and len(distance_matrix) == len(sub_labels):
        hybrid_dist = distance_matrix
    else:
        text_dist = cosine_distances(sub_embeddings)
        date_vals = pd.to_datetime(sub_dates).values.astype('datetime64[D]').astype(float)
        date_diffs = np.abs(date_vals[:, None] - date_vals[None, :])
        time_penalty = 1.0 - np.exp(-date_diffs / tau_days)
        
        hybrid_dist = (1.0 - alpha) * text_dist + alpha * time_penalty
        np.fill_diagonal(hybrid_dist, 0.0)
        hybrid_dist = np.clip(hybrid_dist, 0.0, 1.0)

    # 4. Mathematical Quality Metrics
    try:
        sil = float(silhouette_score(hybrid_dist, sub_labels, metric='precomputed'))
        db_index = float(davies_bouldin_score(sub_embeddings, sub_labels))
    except Exception:
        sil = 0.0
        db_index = 0.0

    # 5. Domain Metrics (Temporal Coherence & Cluster Distribution)
    cluster_counts = cast(pd.Series, df['cluster'].value_counts())
    multi_clusters_count = int((cluster_counts > 1).sum())
    singletons_count = int((cluster_counts == 1).sum())

    # Fast Vectorized Event Span Calculation
    multi_cluster_series = cast(pd.Series, cluster_counts[cluster_counts > 1])
    multi_cluster_ids = multi_cluster_series.index.tolist()
    multi_df = df[df['cluster'].isin(multi_cluster_ids)]
    
    if not multi_df.empty:
        spans_series = multi_df.groupby('cluster')['date'].apply(
            lambda x: (cast(pd.Series, x).max() - cast(pd.Series, x).min()).days
        )
        avg_span = float(spans_series.mean())
    else:
        avg_span = 0.0

    return {
        "silhouette": round(sil, 4),
        "davies_bouldin": round(db_index, 4),
        "n_clusters": int(n_clusters),
        "multi_article_clusters": multi_clusters_count,
        "singletons": singletons_count,
        "singleton_ratio": round(singletons_count / n_samples, 4),
        "avg_cluster_span_days": round(avg_span, 2)
    }


def save_metrics_json(metrics: dict, save_path: str) -> None:
    """
    Converts NumPy scalar types to standard Python primitives 
    and exports metrics report to a formatted JSON file.
    """
    clean_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (np.floating, np.integer)):
            clean_metrics[key] = value.item()
        else:
            clean_metrics[key] = value

    dirname = os.path.dirname(save_path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as file:
        json.dump(clean_metrics, file, indent=4)
    logger.info("Saved evaluation metrics report to %s", save_path)


def load_metrics_json(load_path: str) -> Optional[dict]:
    """Loads saved metrics dictionary from a JSON report file."""
    if not os.path.exists(load_path):
        return None
    with open(load_path, "r", encoding="utf-8") as f:
        return json.load(f)


