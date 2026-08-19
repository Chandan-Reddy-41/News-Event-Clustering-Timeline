"""
Module: src/embedder.py
Description: Generates and caches dense vector embeddings using SentenceTransformers.
             Dynamically uses tuned embedding models from hyperparameters if available.
"""

import logging
import os
from typing import List, cast

import numpy as np
from sentence_transformers import SentenceTransformer

from config import config

logger = logging.getLogger(__name__)


def get_transformer_model() -> SentenceTransformer:
    """
    Dynamically initializes the SentenceTransformer model using active hyperparameters
    or falls back to config.yaml model default.
    """
    model_name = config.get_hyperparameter(
        "embedding_model", 
        fallback=config.model.sentence_transformer_model
    )
    logger.info("Loading SentenceTransformer model: %s", model_name)
    return SentenceTransformer(model_name)


def generate_or_load_embeddings(texts: List[str], save_path: str) -> np.ndarray:
    """
    Generates vector embeddings for a list of news text strings or loads them from disk cache.

    Args:
        texts (List[str]): List of news content strings ('full_content').
        save_path (str): Path to store or read cached numpy embeddings.

    Returns:
        np.ndarray: 2D array of dense vector embeddings.
    """
    # Load cached embeddings if available and valid
    if os.path.exists(save_path):
        logger.info("Loading cached embeddings from %s", save_path)
        try:
            embeddings = np.load(save_path)
            if len(embeddings) == len(texts):
                return cast(np.ndarray, embeddings)
            logger.warning("Cache count mismatch. Re-encoding embeddings.")
        except Exception as exc:
            logger.warning("Failed to read cache file (%s). Re-encoding.", exc)

    # Initialize model dynamically
    model = get_transformer_model()

    # Encode text matrix explicitly requesting NumPy output
    logger.info("Encoding %s articles.", len(texts))
    raw_embeddings = model.encode(
        texts,
        batch_size=config.model.batch_size,
        show_progress_bar=False,
        normalize_embeddings=config.model.normalize_embeddings,
        convert_to_numpy=True,
    )

    # Cast to np.ndarray so Pyright understands the return type
    embeddings = cast(np.ndarray, raw_embeddings)

    # Save to disk cache
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.save(save_path, embeddings)
    logger.info("Embeddings cached to %s", save_path)

    return embeddings