"""
Module: src/data_loader.py
Description: Ingests raw news datasets (CSV, JSON, JSONL), standardizes schema headers,
             sanitizes text, filters by target year, and exports local CSV copies.
"""

import logging
import os
import re
from typing import Optional

import pandas as pd

from config import config

logger = logging.getLogger(__name__)


# Canonical schema order required across downstream pipeline modules
EXPECTED_PIPELINE_COLUMNS = [
    'date',
    'headline',
    'short_description',
    'category',
    'authors',
    'link'
]

# Mapping dictionary to standardize incoming dataset headers
COLUMN_MAPPINGS = {
    'title': 'headline',
    'news_title': 'headline',
    'article_title': 'headline',
    'heading': 'headline',
    'text': 'short_description',
    'description': 'short_description',
    'content': 'short_description',
    'summary': 'short_description',
    'published_date': 'date',
    'publishedat': 'date',
    'publish_date': 'date',
    'time': 'date',
    'timestamp': 'date',
    'topic': 'category',
    'section': 'category',
    'author': 'authors',
    'byline': 'authors',
    'url': 'link',
    'source_url': 'link'
}


def clean_text(text: str) -> str:
    """Strips HTML tags and collapses extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def load_news_data(file_path: Optional[str] = None, target_year: Optional[int] = None) -> Optional[pd.DataFrame]:
    """
    Ingests and standardizes raw news files for a specified execution target year.
    """
    file_path = file_path or config.data.raw_data_path
    target_year = target_year or config.project.target_years[0]

    if not os.path.exists(file_path):
        logger.error("File path does not exist: %s", file_path)
        return None

    try:
        # File parsing by extension
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.csv':
            df = pd.read_csv(file_path)
        elif ext in ['.json', '.jsonl']:
            try:
                df = pd.read_json(file_path, lines=True)
            except Exception:
                df = pd.read_json(file_path)
        else:
            logger.error("Unsupported file extension: %s", ext)
            return None

        # Normalize column names and remove duplicates
        df.columns = [str(col).strip().lower() for col in df.columns]
        df = df.loc[:, ~df.columns.duplicated()].copy()
        df.rename(columns=COLUMN_MAPPINGS, inplace=True)

        if 'headline' not in df.columns:
            logger.error("Dataset missing mandatory 'headline' column.")
            return None

        # Populate defaults for missing non-critical columns
        defaults = {
            'short_description': '',
            'category': 'GENERAL',
            'authors': 'Unknown',
            'link': '#'
        }
        for col, default_val in defaults.items():
            if col not in df.columns:
                df[col] = default_val

        # Process dates and filter for target year
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df = df.dropna(subset=['date']).copy()
            
            available_years = df['date'].dt.year.unique()
            if target_year in available_years:
                df = df[df['date'].dt.year == target_year].reset_index(drop=True)
            else:
                logger.warning("Year %s not in data. Available years: %s", target_year, available_years)
        else:
            df['date'] = pd.to_datetime(f'{target_year}-01-01')

        # Clean text and remove duplicates
        df['headline'] = df['headline'].apply(clean_text)
        df['short_description'] = df['short_description'].fillna('').apply(clean_text)
        df = df[df['headline'] != ''].copy()
        df = df.drop_duplicates(subset=['headline']).reset_index(drop=True)

        # Enforce column order and synthesize text for embedding
        df = df[EXPECTED_PIPELINE_COLUMNS].copy()
        df['full_content'] = df['headline'] + ". " + df['short_description']

        logger.info("Loaded %s records for year %s.", len(df), target_year)
        return df

    except Exception as exc:
        logger.exception("Failed during data ingestion: %s", exc)
        return None


def save_local_csv_copy(df: pd.DataFrame, year: int) -> Optional[str]:
    """Saves an offline CSV copy of processed data if enabled in config."""
    if not config.exports.save_local_csv:
        return None

    output_dir = config.data.processed_dir
    file_name = f"local_analysis_clusters_{year}.csv"
    save_path = os.path.join(output_dir, file_name)

    df.to_csv(save_path, index=False, encoding="utf-8")
    logger.info("Saved offline CSV copy to: %s", save_path)
    return save_path