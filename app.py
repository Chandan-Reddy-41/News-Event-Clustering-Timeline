"""Canonical Streamlit entry point for the AI News Event Tracker dashboard."""

import logging
import os
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

try:
    import streamlit as st
except ImportError as exc:
    raise SystemExit(
        "Streamlit is required to run this app. Install dependencies with: pip install -r requirements.txt"
    ) from exc

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import config

st.set_page_config(
    page_title=config.ui.page_title,
    page_icon=config.ui.page_icon,
    layout=config.ui.layout,
    initial_sidebar_state=config.ui.initial_sidebar_state,
)

logger.info("Starting AI News Event Tracker dashboard")

try:
    import app_ui

    app_ui.run_dashboard()
except Exception as exc:
    logger.exception("Dashboard startup failed: %s", exc)
    st.markdown(
        f"""
        <div style="
            padding: 1.5rem;
            border-radius: 10px;
            background-color: rgba(239, 68, 68, 0.1);
            border: 1px solid rgba(239, 68, 68, 0.3);
            color: #FCA5A5;
            margin-top: 2rem;
        ">
            <h3 style="margin-top: 0; color: #EF4444;">⚠️ System Notice</h3>
            <p style="font-size: 1rem; color: #F8FAFC;">The dashboard encountered an unexpected issue while loading system components or processing data.</p>
            <p style="font-size: 0.88rem; color: #94A3B8; margin-bottom: 0;"><strong>Technical Details:</strong> <code>{exc}</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )