"""Visualization helpers for Streamlit pages."""

import logging
from io import BytesIO
from pathlib import Path

import jieba
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

# Try to find a Chinese-capable font
CHINESE_FONT_PATHS = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


def _get_font_path() -> str | None:
    for fp in CHINESE_FONT_PATHS:
        if Path(fp).exists():
            return fp
    return None


LABEL_COLORS: dict[str, str] = {
    "positive": "#52c41a",
    "neutral": "#faad14",
    "negative": "#f5222d",
}
LABEL_NAMES: dict[str, str] = {
    "positive": "积极",
    "neutral": "中性",
    "negative": "消极",
}


def plot_sentiment_pie(counts: dict[str, int]) -> go.Figure:
    """Plotly pie chart of sentiment distribution."""
    labels = [LABEL_NAMES.get(k, k) for k in counts.keys()]
    values = list(counts.values())
    colors = [LABEL_COLORS.get(k, "#999") for k in counts.keys()]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                marker=dict(colors=colors),
                hole=0.4,
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        title="情感分布 (Sentiment Distribution)",
        height=400,
    )
    return fig


def plot_sentiment_bar(counts: dict[str, int]) -> go.Figure:
    """Plotly bar chart of sentiment distribution."""
    labels = [LABEL_NAMES.get(k, k) for k in counts.keys()]
    values = list(counts.values())
    colors = [LABEL_COLORS.get(k, "#999") for k in counts.keys()]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker=dict(color=colors),
                text=values,
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="情感统计 (Sentiment Counts)",
        xaxis_title="情感类别",
        yaxis_title="数量",
        height=400,
    )
    return fig


def plot_confidence_histogram(confidences: list[float]) -> go.Figure:
    """Plotly histogram of confidence scores."""
    fig = px.histogram(
        confidences,
        nbins=20,
        range_x=[0, 1],
        title="置信度分布 (Confidence Distribution)",
        labels={"value": "置信度", "count": "频次"},
    )
    fig.update_layout(height=350)
    return fig


def generate_wordcloud(
    texts: list[str],
    max_words: int = 100,
) -> BytesIO:
    """Generate wordcloud image and return as BytesIO."""
    font_path = _get_font_path()
    words: list[str] = []
    for text in texts:
        words.extend(jieba.cut(text, cut_all=False))
    text_str = " ".join(w for w in words if len(w.strip()) > 1)

    wc = WordCloud(
        font_path=font_path,
        width=800,
        height=400,
        max_words=max_words,
        background_color="white",
        colormap="viridis",
        collocations=False,
    )
    wc.generate(text_str)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    fig.tight_layout(pad=0)

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def plot_timeline(records: pd.DataFrame) -> go.Figure:
    """Plotly line chart of sentiment counts over time."""
    if records.empty:
        return go.Figure()

    records = records.copy()
    records["date"] = pd.to_datetime(records["created_at"]).dt.date
    daily = records.groupby(["date", "sentiment"]).size().reset_index(name="count")

    fig = px.line(
        daily,
        x="date",
        y="count",
        color="sentiment",
        title="情感趋势 (Sentiment Trend)",
        labels={"date": "日期", "count": "数量", "sentiment": "情感"},
        color_discrete_map=LABEL_COLORS,
    )
    fig.update_layout(height=400)
    return fig
