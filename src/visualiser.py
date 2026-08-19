"""
Module: src/visualiser.py
Description: Generates clean Plotly visualisations for news timelines, 
             event dynamics, and top event rankings.
"""

from typing import cast
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd


def _get_cluster_col(df: pd.DataFrame) -> str:
    """Helper to detect whether the cluster ID column is 'cluster' or 'cluster_id'."""
    if 'cluster' in df.columns:
        return 'cluster'
    elif 'cluster_id' in df.columns:
        return 'cluster_id'
    else:
        raise KeyError("DataFrame must contain either 'cluster' or 'cluster_id' column.")


# =====================================================================
# 1. INTERACTIVE TIMELINE (Single Event Evolution)
# =====================================================================
def create_interactive_timeline(event_data: pd.DataFrame, cluster_title: str) -> go.Figure:
    """
    Creates an interactive Plotly timeline for news articles in a single cluster.
    """
    event_data = event_data.sort_values('date').copy()
    
    event_data['date'] = pd.to_datetime(event_data['date'])
    event_data['display_date'] = event_data['date'].dt.strftime('%b %d, %Y')
    
    if 'authors' not in event_data.columns:
        event_data['authors'] = "N/A"
    else:
        event_data['authors'] = event_data['authors'].fillna("N/A")

    if 'category' not in event_data.columns:
        event_data['category'] = "GENERAL"
    else:
        event_data['category'] = event_data['category'].fillna("GENERAL")

    fig = px.scatter(
        event_data,
        x='date',
        y=[1] * len(event_data),
        hover_name='headline',
        custom_data=['display_date', 'authors', 'category'],
        color_discrete_sequence=['#0D9488'],
        template="plotly_white"
    )

    fig.update_traces(
        marker=dict(size=14, opacity=0.9, symbol='circle', line=dict(width=1.5, color='#0F766E')),
        hovertemplate="<b>%{hovertext}</b><br><br>" +
                      "📅 Date: %{customdata[0]}<br>" +
                      "✍️ Author/Source: %{customdata[1]}<br>" +
                      "🏷️ Category: %{customdata[2]}<extra></extra>"
    )

    fig.update_layout(
        title=dict(text=f"<b>Evolution Timeline:</b> {cluster_title[:65]}...", font=dict(size=16)),
        xaxis_title="Timeline Date",
        yaxis_visible=False,
        yaxis_showticklabels=False,
        height=320,
        margin=dict(l=20, r=20, t=50, b=20),
        hoverlabel=dict(bgcolor="#1E293B", font_color="#F8FAFC", font_size=12, font_family="sans-serif"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    return fig


# =====================================================================
# 2. EVENT BEHAVIOR MATRIX (Duration vs. Coverage Volume)
# =====================================================================
def create_event_behavior_matrix(df: pd.DataFrame) -> go.Figure:
    """
    Scatter plot comparing Event Duration (Days) vs. Article Volume.
    """
    cluster_col = _get_cluster_col(df)
    event_stats = []
    
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])

    for c_id, raw_group in df.groupby(cluster_col):
        # Explicitly cast group to pd.DataFrame to inform static type checkers
        group = cast(pd.DataFrame, raw_group)
        if len(group) > 1:
            span_days = max(1, (group['date'].max() - group['date'].min()).days)
            
            title_series = cast(pd.Series, group['event_title'] if 'event_title' in group.columns else group['headline'])
            category_series = cast(pd.Series, group['category'] if 'category' in group.columns else pd.Series(["GENERAL"]))
            
            title = title_series.iloc[0]
            category = category_series.iloc[0] if not category_series.empty else "GENERAL"
            
            event_stats.append({
                'cluster_id': c_id,
                'event_title': str(title)[:65] + "...",
                'article_count': len(group),
                'span_days': span_days,
                'category': category
            })
            
    stats_df = pd.DataFrame(event_stats)
    
    if stats_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No multi-article clusters available to display behavior matrix.", showarrow=False)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        return fig

    fig = px.scatter(
        stats_df,
        x='span_days',
        y='article_count',
        color='category',
        size='article_count',
        hover_name='event_title',
        labels={
            'span_days': 'Event Duration (Days)',
            'article_count': 'Total Articles Grouped',
            'category': 'Category'
        },
        title="<b>Event Dynamics: Lifespan vs. Coverage Volume</b>",
        template="plotly_white"
    )

    fig.update_layout(
        margin=dict(l=20, r=20, t=40, b=20),
        height=450,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#1E293B", font_color="#F8FAFC")
    )
    return fig


# =====================================================================
# 3. TOP DISCOVERED EVENTS (Ranked Sagas)
# =====================================================================
def create_top_events_chart(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """
    Horizontal bar chart listing top largest discovered events by article count.
    """
    cluster_col = _get_cluster_col(df)
    counts = cast(pd.Series, df[cluster_col].value_counts())

    # 1. Cast the filtered output to pd.Series first
    filtered_counts = cast(pd.Series, counts[counts > 1])
    
    # Cast filtered series to pd.Series so .head() is recognized
    multi_counts_series = filtered_counts.head(top_n)
    multi_counts = multi_counts_series.reset_index()
    multi_counts.columns = [cluster_col, 'count']

    titles = []
    for c_id in multi_counts[cluster_col]:
        cluster_rows = cast(pd.DataFrame, df[df[cluster_col] == c_id])
        if 'event_title' in cluster_rows.columns:
            title_col = cast(pd.Series, cluster_rows['event_title'])
        else:
            title_col = cast(pd.Series, cluster_rows['headline'])
        
        t = title_col.iloc[0]
        titles.append(str(t)[:65] + "...")
        
    multi_counts['title'] = titles

    fig = px.bar(
        multi_counts,
        x='count',
        y='title',
        orientation='h',
        text='count',
        title=f"<b>Top {len(multi_counts)} Major Discovered News Event Sagas</b>",
        labels={'count': 'Number of Articles', 'title': 'Lead Event Headline'},
        color='count',
        color_continuous_scale='Tealgrn',
        template="plotly_white"
    )

    fig.update_layout(
        yaxis=dict(autorange="reversed"),
        height=450,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="#1E293B", font_color="#F8FAFC")
    )
    return fig