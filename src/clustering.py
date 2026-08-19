"""
Module: src/clustering.py
Description: Performs Agglomerative Clustering using active hyperparameters,
             extracts medoid event titles/summaries, and exports .joblib dashboard bundles.
"""

import logging
import os
from typing import Optional, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_distances

from config import config

logger = logging.getLogger(__name__)


def compute_time_decay_distance_matrix(
    embeddings: np.ndarray, 
    dates: pd.Series, 
    alpha: float = 0.35, 
    tau_days: float = 7.0
) -> np.ndarray:
    """
    Computes a hybrid distance matrix combining text cosine distance with exponential temporal decay.

    Args:
        embeddings (np.ndarray): Dense article vector embeddings (N, D).
        dates (pd.Series): Publication timestamps for each article.
        alpha (float): Weight assigned to temporal penalty relative to text distance.
        tau_days (float): Scale parameter in days controlling time decay rate.

    Returns:
        np.ndarray: Symmetric hybrid distance matrix of shape (N, N).
    """
    # 1. Calculate semantic text distance matrix
    text_dist = cosine_distances(embeddings)

    # 2. Calculate temporal difference matrix in days
    date_values = pd.to_datetime(dates).values.astype('datetime64[D]').astype(float)
    date_diff_matrix = np.abs(date_values[:, None] - date_values[None, :])

    # 3. Compute exponential time penalty: 1 - exp(-|t1 - t2| / tau)
    time_penalty = 1.0 - np.exp(-date_diff_matrix / tau_days)

    # 4. Combine into hybrid distance matrix
    hybrid_dist = (1.0 - alpha) * text_dist + alpha * time_penalty
    np.fill_diagonal(hybrid_dist, 0.0)

    return np.clip(hybrid_dist, 0.0, 1.0)


def perform_clustering(embeddings: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """
    Groups news embeddings into clusters using resolved time-aware hyperparameters.
    """
    alpha = float(config.get_hyperparameter("alpha", 0.35))
    tau_days = float(config.get_hyperparameter("tau_days", 7.0))
    distance_threshold = float(
        config.get_hyperparameter("distance_threshold", config.clustering.distance_threshold)
    )

    logger.info("Computing time-decay matrix with alpha=%s and tau=%s days.", alpha, tau_days)
    date_series = cast(pd.Series, df['date'])
    dist_matrix = compute_time_decay_distance_matrix(
        embeddings=embeddings,
        dates=date_series,
        alpha=alpha,
        tau_days=tau_days,
    )

    logger.info("Fitting agglomerative clustering with threshold=%s.", distance_threshold)
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric='precomputed',
        linkage='average',
    )
    cluster_labels = model.fit_predict(dist_matrix)
    return cluster_labels


def generate_cluster_summaries(df: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    """
    Finds the medoid article for each cluster to act as the Event Title and generates a 2-line summary.
    """
    summaries = {}

    for cluster_id, group in df.groupby('cluster'):
        cluster_indices = group.index.tolist()
        cluster_vecs = embeddings[cluster_indices]

        # Compute centroid
        centroid = np.mean(cluster_vecs, axis=0)

        # Cosine similarity to centroid to pick medoid
        dots = np.dot(cluster_vecs, centroid)
        norms = np.linalg.norm(cluster_vecs, axis=1) * np.linalg.norm(centroid)
        sims = dots / np.maximum(norms, 1e-10)

        medoid_idx = np.argmax(sims)
        rep_article = group.iloc[medoid_idx]

        event_title = rep_article['headline']
        line1 = rep_article['short_description'] if rep_article['short_description'] else event_title
        
        min_date = group['date'].min().strftime('%b %d')
        max_date = group['date'].max().strftime('%b %d, %Y')
        line2 = f"This event spans {len(group)} reported stories from {min_date} to {max_date}."

        summaries[cluster_id] = {
            "event_title": event_title,
            "summary_2line": f"{line1}\n{line2}"
        }

    summary_df = pd.DataFrame.from_dict(summaries, orient='index').reset_index()
    summary_df.rename(columns={'index': 'cluster'}, inplace=True)
    return summary_df


def export_dashboard_joblib(
    df: pd.DataFrame,
    summary_df: pd.DataFrame,
    year: int,
    model_obj: Optional[AgglomerativeClustering] = None
) -> str:
    """
    Packages data, summaries, active hyperparameters, and fitted model into a single .joblib file.
    """
    output_dir = config.artifacts.models_dir
    os.makedirs(output_dir, exist_ok=True)
    
    file_name = f"model_{year}.joblib"
    save_path = os.path.join(output_dir, file_name)

    artifact_bundle = {
        "data": df,
        "summaries": summary_df,
        "year": year,
        "hyperparameters": getattr(config, 'hyperparameters', {}),
        "total_articles": len(df),
        "total_clusters": len(summary_df),
        "model": model_obj
    }

    joblib.dump(artifact_bundle, save_path, compress=3)
    logger.info("Dashboard artifact bundled to %s", save_path)

    return save_path