"""
Module: main.py
Description: End-to-end orchestration pipeline for AI News Event Tracking.
             Ingests news data, generates/caches embeddings, performs hierarchical
             agglomerative clustering using dynamic hyperparameter tuning, 
             computes evaluation metrics, and exports Streamlit dashboard artifacts.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.clustering import export_dashboard_joblib, generate_cluster_summaries, perform_clustering
from config import config
from src.data_loader import load_news_data, save_local_csv_copy
from src.embedder import generate_or_load_embeddings
from src.embedding_diagnostic import diagnose_embeddings
from src.evaluator import compute_clustering_metrics, save_metrics_json


def run_pipeline(target_year: int = 2022) -> Optional[pd.DataFrame]:
    """
    Executes the complete AI News Event Tracking pipeline:
    1. Ingests and cleans raw news data for the specified target year.
    2. Generates or loads cached vector embeddings.
    3. Hierarchically clusters articles into event stories based on active hyperparameters.
    4. Extracts cluster medoid titles and synthesizes 2-line event summaries.
    5. Computes mathematical & domain evaluation metrics (Silhouette, Davies-Bouldin, Event Spans).
    6. Exports serialized .joblib artifacts and evaluation reports.
    """
    logger.info("%s", "=" * 60)
    logger.info("STARTING AI NEWS EVENT TRACKING PIPELINE")
    logger.info("%s", "=" * 60)

    raw_data_path = config.data.raw_data_path
    embedding_cache_path = os.path.join(config.artifacts.embeddings_dir, f"embeddings_{target_year}.npy")
    metrics_report_path = os.path.join(config.artifacts.models_dir, f"metrics_{target_year}.json")

    logger.info("Step 1/5: loading and standardizing data for year %s", target_year)
    df = load_news_data(file_path=raw_data_path, target_year=target_year)

    if df is None or df.empty:
        logger.error("Dataset ingestion failed or returned zero records. Aborting.")
        return None

    logger.info("Loaded %s articles for analysis.", len(df))

    logger.info("Step 2/5: generating embedding matrix")
    embeddings = generate_or_load_embeddings(texts=df["full_content"].tolist(), save_path=embedding_cache_path)
    logger.info("Embedding matrix shape: %s", embeddings.shape)

    diag_metrics = diagnose_embeddings(embeddings)

    logger.info("Step 3/5: clustering articles into event groups")
    df["cluster"] = perform_clustering(embeddings=embeddings, df=df)
    total_clusters = int(df["cluster"].nunique())
    multi_article_clusters = int((df["cluster"].value_counts() > 1).sum())
    logger.info("Discovered %s total clusters (%s multi-article events).", total_clusters, multi_article_clusters)

    logger.info("Step 4/5: generating cluster summaries")
    summary_df = generate_cluster_summaries(df, embeddings)
    df = df.merge(summary_df, on="cluster", how="left")

    logger.info("Step 5/5: computing clustering metrics")
    metrics = compute_clustering_metrics(embeddings, df)
    metrics["embedding_diagnostics"] = diag_metrics

    save_metrics_json(metrics, metrics_report_path)

    logger.info("Evaluation metrics: total articles=%s silhouette=%s davies_bouldin=%s", len(df), metrics.get("silhouette", 0), metrics.get("davies_bouldin", 0))

    save_local_csv_copy(df, year=target_year)
    joblib_path = export_dashboard_joblib(df=df, summary_df=summary_df, year=target_year, model_obj=None)
    logger.info("Pipeline completed successfully. Artifact saved to %s", joblib_path)

    logger.info("Top major discovered stories:")
    cluster_counts = df["cluster"].value_counts()
    top_events = pd.Series(cluster_counts[cluster_counts > 1]).head(5)

    if top_events.empty:
        logger.warning("No multi-article clusters formed. Check the distance threshold.")
    else:
        for cluster_id, count in top_events.items():
            event_info = df[df["cluster"] == cluster_id].iloc[0]
            title = event_info.get("event_title", "Untitled Event")
            raw_summary = event_info.get("summary_2line", "")
            summary = raw_summary.replace("\n", " ") if pd.notna(raw_summary) else ""
            logger.info("Event cluster #%s (%s articles): %s | %s", cluster_id, count, title, summary)

    return df


if __name__ == "__main__":
    target_years = getattr(config.project, "target_years", None) or [config.pipeline.default_target_year]
    for year in target_years:
        logger.info("%s", "=" * 60)
        logger.info("PROCESSING TARGET YEAR: %s", year)
        logger.info("%s", "=" * 60)
        run_pipeline(target_year=year)