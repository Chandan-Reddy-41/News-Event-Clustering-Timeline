"""Embedding quality diagnostics for semantic clustering."""

import logging

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def diagnose_embeddings(embeddings: np.ndarray, sample_size: int = 2000) -> dict:
    """Compute diagnostic statistics for the embedding space."""
    if len(embeddings) < 2:
        logger.warning("Not enough embeddings to run diagnostics.")
        return {}

    if len(embeddings) > sample_size:
        indices = np.random.choice(len(embeddings), size=sample_size, replace=False)
        sample_embeds = embeddings[indices]
    else:
        sample_embeds = embeddings

    similarity_matrix = cosine_similarity(sample_embeds)
    upper_triangle = np.triu_indices_from(similarity_matrix, k=1)
    pairwise_sims = similarity_matrix[upper_triangle]

    metrics = {
        "mean_similarity": float(np.mean(pairwise_sims)),
        "std_similarity": float(np.std(pairwise_sims)),
        "min_similarity": float(np.min(pairwise_sims)),
        "max_similarity": float(np.max(pairwise_sims)),
        "p25_similarity": float(np.percentile(pairwise_sims, 25)),
        "p75_similarity": float(np.percentile(pairwise_sims, 75)),
    }

    logger.info("Embedding diagnostics: mean=%s std=%s p25=%s p75=%s", metrics["mean_similarity"], metrics["std_similarity"], metrics["p25_similarity"], metrics["p75_similarity"])

    if metrics["mean_similarity"] > 0.70:
        logger.warning("High mean similarity detected; embeddings may be over-clustered.")
    elif metrics["mean_similarity"] < 0.15:
        logger.warning("Low mean similarity detected; embeddings may be overly sparse.")
    else:
        logger.info("Embedding variance is healthy for semantic clustering.")

    return metrics