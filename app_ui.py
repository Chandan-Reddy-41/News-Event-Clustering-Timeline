"""Canonical Streamlit dashboard for the AI News Event Tracker."""

import os
import shutil
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

from config import config
from src.metrics_loader import load_metrics_json
from src.visualiser import (
    create_event_behavior_matrix,
    create_interactive_timeline,
    create_top_events_chart,
)


def _render_welcome_overlay() -> None:
    """Show a one-time startup loader and welcome screen while the dashboard initializes."""
    if getattr(st.session_state, "welcomed", False):
        return

    welcome_placeholder = st.empty()
    status_placeholder = st.empty()
    progress_bar = st.progress(0)

    with welcome_placeholder.container():
        st.markdown(
            f"""
            <style>
                .welcome-card {{
                    padding: 2.5rem 2rem;
                    border-radius: 14px;
                    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
                    border: 1px solid rgba(255, 255, 255, 0.12);
                    color: #F8FAFC !important;
                    text-align: center;
                    box-shadow: 0 15px 30px rgba(0, 0, 0, 0.35);
                    margin: 2rem auto 1.25rem auto;
                    max-width: 780px;
                }}
                .welcome-title {{
                    font-size: 2.1rem;
                    font-weight: 700;
                    margin-bottom: 10px;
                    color: #FFFFFF !important;
                    letter-spacing: -0.02em;
                }}
                .welcome-subtitle {{
                    font-size: 1.15rem;
                    color: #38BDF8 !important;
                    font-weight: 600;
                    margin-bottom: 14px;
                }}
                .welcome-desc {{
                    font-size: 0.95rem;
                    color: #94A3B8 !important;
                    line-height: 1.6;
                    max-width: 620px;
                    margin: 0 auto;
                }}
                .startup-status {{
                    text-align: center;
                    color: #CBD5E1;
                    font-size: 0.92rem;
                    margin-top: 0.75rem;
                    margin-bottom: 0.5rem;
                }}
            </style>
            <div class="welcome-card">
                <div class="welcome-title">{config.ui.welcome_title}</div>
                <div class="welcome-subtitle">{config.ui.welcome_subtitle}</div>
                <div class="welcome-desc">{config.ui.welcome_description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    startup_steps = [
        "Loading app configuration...",
        "Checking available datasets...",
        "Preparing dashboard components...",
        "Dashboard ready to display...",
    ]

    for index, step in enumerate(startup_steps, start=1):
        status_placeholder.markdown(
            f"<div class='startup-status'>{step}</div>",
            unsafe_allow_html=True,
        )
        progress_bar.progress(index / len(startup_steps))
        time.sleep(0.7)

    time.sleep(0.3)
    status_placeholder.empty()
    progress_bar.empty()
    welcome_placeholder.empty()
    setattr(st.session_state, "welcomed", True)


def _render_global_css() -> None:
    st.markdown("""
    <style>
        div[data-testid="stMetricValue"] { font-size: 1.8rem; font-weight: 600; }
        .tech-pill {
            display: inline-block;
            background-color: #0F766E;
            color: #FFFFFF !important;
            padding: 4px 12px;
            border-radius: 16px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-right: 6px;
        }
        .social-btn {
            display: flex !important;
            align-items: center !important;
            gap: 12px !important;
            padding: 8px 12px !important;
            margin: 6px 0px !important;
            border-radius: 8px !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
            background-color: transparent !important;
            color: inherit !important;
            text-decoration: none !important;
            font-weight: 500 !important;
            font-size: 0.88rem !important;
            transition: all 0.2s ease-in-out !important;
        }
        .social-btn:hover {
            background-color: rgba(255, 255, 255, 0.08) !important;
            border-color: rgba(255, 255, 255, 0.3) !important;
        }
        .social-icon {
            width: 18px !important;
            height: 18px !important;
            fill: currentColor !important;
            flex-shrink: 0 !important;
        }
    </style>
    """, unsafe_allow_html=True)


def _get_hf_settings() -> tuple[str, str | None]:
    """Return the configured Hugging Face repo ID and optional token."""
    repo_id = None
    token = None

    if hasattr(st, "secrets"):
        repo_id = st.secrets.get("HF_REPO_ID") or st.secrets.get("HUGGINGFACE_REPO_ID")
        token = st.secrets.get("HF_TOKEN") or st.secrets.get("HUGGINGFACE_TOKEN")

    if not repo_id:
        repo_id = os.getenv("HF_REPO_ID") or os.getenv("HUGGINGFACE_REPO_ID") or config.huggingface.repo_id
    if not token:
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")

    return repo_id, token


@st.cache_data(show_spinner=False)
def _resolve_model_file(filename: str) -> str | None:
    """Return a local artifact path or download the file into the project cache."""
    artifact_dir = Path(config.artifacts.models_dir)
    local_path = artifact_dir / filename

    if local_path.exists():
        return str(local_path)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    repo_id, token = _get_hf_settings()
    if not repo_id:
        return None

    try:
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            repo_type=config.huggingface.repo_type,
            filename=filename,
            token=token,
        )
        final_path = local_path
        if Path(downloaded_path).resolve() != final_path.resolve():
            shutil.copy2(downloaded_path, final_path)
        return str(final_path)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_artifact(artifact_path: str):
    if not artifact_path:
        return None
    artifact_file = Path(artifact_path)
    if not artifact_file.exists():
        return None
    return joblib.load(artifact_file)


def _resolve_year_metrics(target_year: int) -> dict:
    """Load metrics for the selected year from the local file or a remote Hugging Face artifact."""
    metrics_filename = f"metrics_{target_year}.json"
    metrics_path = _resolve_model_file(metrics_filename)
    if not metrics_path:
        return {}

    metrics = load_metrics_json(metrics_path)
    return metrics or {}


def run_dashboard() -> None:
    _render_welcome_overlay()
    _render_global_css()

    st.title(config.ui.dashboard_title)
    st.caption(config.ui.dashboard_caption)

    with st.expander(config.ui.system_architecture_title, expanded=False):
        st.markdown(
            f"""
            This platform delivers enterprise-grade news aggregation and story-chain discovery:

            * **NLP Vector Embeddings:** HuggingFace `SentenceTransformers` (`{config.model.sentence_transformer_model}`) mapped into dense semantic vectors.
            * **Clustering Engine:** **Agglomerative Hierarchical Clustering** with dynamic cosine distance thresholds and time-decay penalty parameters.
            * **Temporal Dynamics:** Automated grouping of breaking news spikes vs. multi-month ongoing sagas.
            * **Serving Stack:** Python 3.10+, Streamlit UI Engine, Plotly Interactive Visuals, Joblib Artifact Persistence.
            """
        )
        st.markdown("""
        <span class="tech-pill">SentenceTransformers</span>
        <span class="tech-pill">Agglomerative Clustering</span>
        <span class="tech-pill">Plotly Engine</span>
        <span class="tech-pill">Streamlit Enterprise</span>
        """, unsafe_allow_html=True)

    st.divider()

    # --- SIDEBAR: dataset year & category filters ---
    st.sidebar.header("📌 Filters & Dataset")

    available_years = getattr(config.project, "target_years", None) or [config.pipeline.default_target_year]
    target_year = st.sidebar.selectbox("Select Dataset Year", available_years, index=0)

    model_filename = f"model_{target_year}.joblib"
    model_path = _resolve_model_file(model_filename)
    artifact = _load_artifact(model_path) if model_path else None

    if artifact is None:
        repo_id, _ = _get_hf_settings()
        repo_hint = f" or download them from {repo_id}" if repo_id else ""
        st.info(
            f"ℹ️ **No dataset found for year {target_year}.** "
            f"Please run `python main.py` to generate model artifacts for this year{repo_hint}."
        )
        st.stop()

    df_raw = artifact["data"].copy()
    cluster_col = 'cluster' if 'cluster' in df_raw.columns else 'cluster_id'
    df_raw['cluster'] = df_raw[cluster_col]
    df_raw['date'] = pd.to_datetime(df_raw['date'])

    if 'category' in df_raw.columns:
        categories = ["All Categories"] + sorted([str(c) for c in df_raw['category'].dropna().unique()])
        selected_category = st.sidebar.selectbox("Filter News Category", categories, index=0)
        df = df_raw[df_raw['category'] == selected_category].copy() if selected_category != "All Categories" else df_raw.copy()
    else:
        df = df_raw.copy()

    st.sidebar.divider()

    # --- TOP METRICS: Volume & System Scale ---
    total_articles = len(df)
    total_clusters = df['cluster'].nunique()
    multi_article_events = (df['cluster'].value_counts() > 1).sum()
    compression_rate = ((1 - (total_clusters / total_articles)) * 100) if total_articles else 0.0

    year_metrics = _resolve_year_metrics(target_year)
    silhouette = year_metrics.get('silhouette')
    sil_display = f"{float(silhouette):.4f}" if silhouette is not None else "N/A"
    davies_bouldin = year_metrics.get('davies_bouldin')
    avg_event_span = year_metrics.get('avg_cluster_span_days')
    singleton_ratio = year_metrics.get('singleton_ratio')

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Articles Ingested",
        f"{total_articles:,}",
        help="Total raw news articles processed through the pipeline for the selected dataset year and category filter."
    )
    col2.metric(
        "Discovered Events",
        f"{total_clusters:,}",
        help="Total distinct event clusters formed by the hierarchical clustering algorithm."
    )
    col3.metric(
        "Multi-Article Stories",
        f"{multi_article_events:,}",
        help="Events containing 2 or more related articles tracking an evolving news saga over time."
    )
    col4.metric(
        "Compression Rate",
        f"{compression_rate:.1f}%",
        help="Estimated redundancy reduction: share of articles absorbed into clustered story groups rather than remaining isolated."
    )

    st.divider()

    # --- TABS ---
    tab_explorer, tab_analytics, tab_data = st.tabs([
        "📍 Event Explorer & Story Timeline",
        "📊 Model Evaluation & Quality Metrics",
        "📁 Raw Dataset & Clusters"
    ])

    with tab_explorer:
        cluster_counts = df['cluster'].value_counts()
        multi_clusters = cluster_counts[cluster_counts > 1].index.tolist()

        if not multi_clusters:
            st.warning("No multi-article stories discovered for this filter criteria.")
        else:
            cluster_options = {}
            for c_id in multi_clusters:
                cluster_rows = df[df['cluster'] == c_id]
                event_title = (
                    cluster_rows['event_title'].iloc[0]
                    if 'event_title' in cluster_rows.columns
                    else cluster_rows['headline'].iloc[0]
                )
                count = cluster_counts[c_id]
                cluster_options[f"Event #{c_id}: {str(event_title)[:65]}... ({count} articles)"] = c_id

            st.subheader("🎯 Select an Event Cluster to Explore")
            selected_label = st.selectbox("Choose Discovered News Story", list(cluster_options.keys()))
            selected_cluster_id = cluster_options[selected_label]

            event_articles = df[df['cluster'] == selected_cluster_id].sort_values('date')
            selected_title = (
                event_articles['event_title'].iloc[0]
                if 'event_title' in event_articles.columns
                else event_articles['headline'].iloc[0]
            )

            if 'summary_2line' in event_articles.columns and pd.notna(event_articles['summary_2line'].iloc[0]):
                st.info(f"### 📝 Automated Event Summary\n\n{event_articles['summary_2line'].iloc[0]}")
            else:
                min_date = event_articles['date'].min().strftime('%b %d, %Y')
                max_date = event_articles['date'].max().strftime('%b %d, %Y')
                st.info(
                    f"**Event Coverage:** Spans **{len(event_articles)} news articles** "
                    f"published from **{min_date}** to **{max_date}**."
                )

            fig_timeline = create_interactive_timeline(event_articles, str(selected_title))
            st.plotly_chart(fig_timeline, width='stretch')

            st.divider()

            st.subheader(f"📖 Articles Grouped in Event #{selected_cluster_id}")
            for _, row in event_articles.iterrows():
                date_str = row['date'].strftime('%b %d, %Y') if pd.notna(row['date']) else "N/A"
                with st.expander(f"📌 {row['headline']} — ({date_str})"):
                    if 'short_description' in row and pd.notna(row['short_description']):
                        st.write(f"**Description:** {row['short_description']}")
                    cat_val = row.get('category', 'GENERAL')
                    author_val = row.get('authors', 'N/A')
                    st.write(f"**Category:** `{cat_val}` | **Author/Source:** {author_val}")
                    if 'link' in row and pd.notna(row['link']) and row['link'] != '#':
                        st.markdown(f"🔗 [Read Original Full Story]({row['link']})")

    with tab_analytics:
        st.subheader("📊 Quality & Model Diagnostics")
        st.caption("Model evaluation metrics loaded from the saved metrics.json artifact for the selected year.")

        metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)

        metrics_col1.metric(
            "Silhouette Score",
            sil_display,
            help="higher values indicate tighter, more distinct clusters; values near 0 suggest weak separation."
        )
        metrics_col2.metric(
            "Davies-Bouldin Index",
            f"{float(davies_bouldin):.4f}" if davies_bouldin is not None else "N/A",
            help="lower values indicate better cluster separation and compactness."
        )
        metrics_col3.metric(
            "Avg. Event Lifespan",
            f"{float(avg_event_span):.1f} days" if avg_event_span is not None else "N/A",
            help="average time span of clustered event groups across publication dates."
        )
        metrics_col4.metric(
            "Singleton Ratio",
            f"{float(singleton_ratio):.3f}" if singleton_ratio is not None else "N/A",
            help="share of articles that remain ungrouped because they do not match any multi-article story."
        )

        st.divider()
        st.subheader("📈 Model Evaluation & Story Distribution")
        st.plotly_chart(create_top_events_chart(df, top_n=10), width='stretch')
        st.divider()
        st.plotly_chart(create_event_behavior_matrix(df), width='stretch')

    with tab_data:
        st.subheader("📄 Clustered News Articles Table")
        display_cols = [c for c in ['date', 'cluster', 'event_title', 'headline', 'category', 'authors', 'link'] if c in df.columns]

        st.dataframe(df[display_cols], width='stretch', hide_index=True)

        csv_data = df[display_cols].to_csv(index=False).encode('utf-8')
        st.download_button(
            label="⬇️ Download Filtered Dataset as CSV",
            data=csv_data,
            file_name=f"news_clusters_{target_year}.csv",
            mime="text/csv"
        )
