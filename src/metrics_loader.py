"""Lightweight utilities for loading precomputed evaluation metrics."""

import json
from pathlib import Path
from typing import Optional


def load_metrics_json(load_path: str) -> Optional[dict]:
    """Load saved metrics dictionary from a JSON report file."""
    path = Path(load_path)

    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)