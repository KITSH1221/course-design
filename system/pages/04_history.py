"""Page 4: History records with query, filter, and delete."""

import logging
import sys
from pathlib import Path
from datetime import date, timedelta

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from system.database.db_manager import DatabaseManager, AppError

logger = logging.getLogger(__name__)


def main() -> None:
    st.title("📋 历史记录")
    st.markdown("查询、筛选、导出和删除分析记录")
    st.markdown("---")

    try:
        db = DatabaseManager(str(PROJECT_ROOT / "database.db"))
    except AppError as e:
        st.error(f"❌ 数据库错误: {e.message}")
        return

    # Filter section
    st.subheader("🔍 筛选条件")

    col1, col2, col3 = st.columns(3)
    with col1:
        sentiment_filter = st.selectbox(
            "情感类别",
            ["全部", "积极", "中性", "消极"],
            index=0,
        )
    with col2:
        today = date.today()
        start_date = st.date_input(
            "开始日期",
            value=today - timedelta(days=30),
            max_value=today,
        )
    with col3:
        end_date = st.date_input(
            "结束日期",
            value=today,
            max_value=today,
        )

    # Pagination
    col1, col2 = st.columns([1, 1])
    with col1:
        page_size = st.selectbox("每页条数", [20, 50, 100], index=0)
    with col2:
        page_num = st.number_input("页码", min_value=1, value=1, step=1)

    # Query
    sentiment_en = None
    if sentiment_filter != "全部":
        sentiment_en = {"积极": "positive", "中性": "neutral", "消极": "negative"}[sentiment_filter]

    offset = (page_num - 1) * page_size

    try:
        total_count = db.get_record_count(sentiment=sentiment_en)
        records = db.query_records(
            sentiment=sentiment_en,
            start_date=str(start_date) if start_date else None,
            end_date=str(end_date) if end_date else None,
            limit=page_size,
            offset=offset,
        )
    except AppError as e:
        st.error(f"❌ 查询失败: {e.message}")
        return

    st.markdown("---")

    # Record count
    st.caption(f"共 {total_count} 条记录，当前第 {page_num} 页（每页 {page_size} 条）")

    if not records:
        st.info("📭 没有找到匹配的记录")
    else:
        # Data table
        df = pd.DataFrame(records)
        df["sentiment"] = df["sentiment"].map(
            {"positive": "😊 积极", "neutral": "😐 中性", "negative": "😞 消极"}
        )
        df["confidence"] = df["confidence"].apply(lambda x: f"{x:.2%}")

        st.dataframe(
            df.rename(columns={
                "id": "ID",
                "text_content": "文本内容",
                "sentiment": "情感",
                "confidence": "置信度",
                "created_at": "分析时间",
            }),
            use_container_width=True,
            hide_index=True,
            column_config={
                "文本内容": st.column_config.TextColumn(width="large"),
            },
        )

    st.markdown("---")

    # Actions
    st.subheader("⚙️ 操作")

    col1, col2, col3 = st.columns(3)

    with col1:
        delete_id = st.number_input(
            "删除指定 ID 的记录",
            min_value=1,
            step=1,
            key="delete_id",
        )
        if st.button("🗑️ 删除此记录", key="delete_btn"):
            try:
                if db.delete_record(int(delete_id)):
                    st.success(f"✅ 记录 {delete_id} 已删除")
                    st.rerun()
                else:
                    st.warning(f"⚠️ 未找到记录 {delete_id}")
            except AppError as e:
                st.error(f"❌ 删除失败: {e.message}")

    with col2:
        if st.button("🗑️ 清空所有记录", type="secondary", key="delete_all_btn"):
            confirm = st.checkbox("确认清空所有历史记录？此操作不可撤销！")
            if confirm:
                try:
                    count = db.delete_all()
                    st.success(f"✅ 已删除 {count} 条记录")
                    st.rerun()
                except AppError as e:
                    st.error(f"❌ 清空失败: {e.message}")

    with col3:
        if records:
            export_df = pd.DataFrame(records)
            csv_data = export_df.to_csv(index=False, encoding="utf-8-sig")
            st.download_button(
                "📥 导出当前结果",
                data=csv_data,
                file_name=f"analysis_history_{date.today()}.csv",
                mime="text/csv",
            )

    # Refresh
    if st.button("🔄 刷新数据"):
        st.rerun()


if __name__ == "__main__":
    main()
