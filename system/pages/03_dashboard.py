"""Page 3: Statistics dashboard with charts and word cloud."""

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from system.database.db_manager import DatabaseManager, AppError
from system.utils.visualization import (
    plot_sentiment_pie,
    plot_sentiment_bar,
    plot_confidence_histogram,
    generate_wordcloud,
    plot_timeline,
)

logger = logging.getLogger(__name__)


def main() -> None:
    st.title("📊 统计仪表盘")
    st.markdown("历史分析数据的可视化统计")
    st.markdown("---")

    try:
        db = DatabaseManager(str(PROJECT_ROOT / "database.db"))
        stats = db.get_statistics()
    except AppError as e:
        st.error(f"❌ 数据库错误: {e.message}")
        return

    if stats["total"] == 0:
        st.info("📭 暂无分析记录，请先使用「情感分析」或「批量分析」功能。")
        return

    # Top-level metrics
    st.subheader("📈 概览")
    col1, col2, col3, col4 = st.columns(4)
    sentiment_dist = stats.get("sentiment_distribution", {})

    with col1:
        st.metric("总分析量", stats["total"])
    with col2:
        pos_count = sentiment_dist.get("positive", 0)
        st.metric("积极", pos_count, delta=f"{pos_count / max(stats['total'], 1) * 100:.1f}%")
    with col3:
        neu_count = sentiment_dist.get("neutral", 0)
        st.metric("中性", neu_count, delta=f"{neu_count / max(stats['total'], 1) * 100:.1f}%")
    with col4:
        neg_count = sentiment_dist.get("negative", 0)
        st.metric("消极", neg_count, delta=f"{neg_count / max(stats['total'], 1) * 100:.1f}%")

    st.markdown("---")

    # Charts
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("情感分布")
        pie_fig = plot_sentiment_pie(sentiment_dist)
        st.plotly_chart(pie_fig, use_container_width=True)

    with col_right:
        st.subheader("情感统计")
        bar_fig = plot_sentiment_bar(sentiment_dist)
        st.plotly_chart(bar_fig, use_container_width=True)

    st.markdown("---")

    # Confidence histogram
    st.subheader("置信度分布")
    all_confidences = []
    for record in stats.get("recent_records", []):
        all_confidences.append(record.get("confidence", 0))
    if all_confidences:
        hist_fig = plot_confidence_histogram(all_confidences)
        st.plotly_chart(hist_fig, use_container_width=True)

    st.markdown("---")

    # Word cloud
    st.subheader("词云")
    sentiment_filter = st.selectbox(
        "筛选情感类别",
        ["全部", "积极", "中性", "消极"],
        key="wc_filter",
    )
    if sentiment_filter == "全部":
        texts = db.get_all_texts()
    else:
        en_label = {"积极": "positive", "中性": "neutral", "消极": "negative"}[sentiment_filter]
        texts = db.get_all_texts(sentiment=en_label)

    if texts:
        wc_image = generate_wordcloud(texts, max_words=100)
        st.image(wc_image, use_container_width=True)
    else:
        st.info("暂无文本数据用于生成词云")

    st.markdown("---")

    # Timeline
    st.subheader("分析趋势")
    recent = stats.get("recent_records", [])
    if recent:
        df = pd.DataFrame(recent)
        timeline_fig = plot_timeline(df)
        st.plotly_chart(timeline_fig, use_container_width=True)

    # Refresh
    if st.button("🔄 刷新数据"):
        st.rerun()


if __name__ == "__main__":
    main()
