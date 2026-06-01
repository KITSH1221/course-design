"""Page 2: Batch sentiment analysis via CSV upload."""

import logging
import sys
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from system.model_loader import model_loader
from system.database.db_manager import DatabaseManager, AppError
from system.utils.visualization import generate_wordcloud

logger = logging.getLogger(__name__)


def main() -> None:
    st.title("📦 批量分析")
    st.markdown("上传 CSV 文件，批量分析文本情感")
    st.markdown("---")

    # Upload section
    st.subheader("1. 上传文件")
    uploaded_file = st.file_uploader(
        "上传 CSV 文件（需包含 `text` 列）",
        type=["csv"],
        help="CSV 文件必须包含名为 'text' 的列，每行为一条待分析的中文文本",
    )

    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(uploaded_file, encoding="utf-8")

        st.markdown("### 预览数据")
        st.dataframe(df.head(10), use_container_width=True)
        st.caption(f"共 {len(df)} 条数据，{len(df.columns)} 列")

        # Column selection
        if "text" not in df.columns:
            st.warning("⚠️ 未检测到 `text` 列，请手动指定文本列")
            text_col = st.selectbox("选择文本列", df.columns.tolist())
        else:
            text_col = "text"
            st.success(f"✅ 已自动识别文本列: `{text_col}`")

        # Model selection
        model_choice = st.selectbox(
            "选择模型",
            ["BERT (推荐)", "BiLSTM", "LSTM"],
            index=0,
            key="batch_model",
        )
        model_name = model_choice.split(" ")[0].lower().replace("(推荐)", "").strip()

        # Batch size
        batch_size = st.slider(
            "批次大小",
            min_value=10,
            max_value=200,
            value=50,
            help="每次并行分析的文本数量",
        )

        # Start button
        if st.button("🔍 开始批量分析", type="primary"):
            texts = df[text_col].fillna("").astype(str).tolist()
            valid_texts = [t for t in texts if t.strip()]
            skipped = len(texts) - len(valid_texts)

            if not valid_texts:
                st.error("❌ 没有有效的文本数据")
                return

            if skipped > 0:
                st.warning(f"⚠️ 跳过 {skipped} 条空文本")

            progress_bar = st.progress(0)
            status_text = st.empty()

            results: list[dict] = []
            total = len(valid_texts)

            for i in range(0, total, batch_size):
                batch = valid_texts[i : i + batch_size]
                status_text.text(f"正在分析... ({min(i + batch_size, total)}/{total})")

                for text in batch:
                    try:
                        result = model_loader.predict(text, model_name)
                        results.append({
                            "text": text,
                            "sentiment": result["sentiment"],
                            "sentiment_cn": result["sentiment_cn"],
                            "confidence": round(result["confidence"], 4),
                        })
                    except Exception as e:
                        logger.warning("Batch prediction error for text: %s", e)
                        results.append({
                            "text": text,
                            "sentiment": "error",
                            "sentiment_cn": "错误",
                            "confidence": 0.0,
                        })

                progress_bar.progress(min(i + batch_size, total) / total)

            status_text.text("")
            st.success(f"✅ 分析完成！共处理 {len(results)} 条文本")

            # Results
            result_df = pd.DataFrame(results)
            st.markdown("### 分析结果")
            st.dataframe(result_df, use_container_width=True)

            # Distribution
            st.markdown("### 情感分布")
            dist = result_df["sentiment_cn"].value_counts()
            st.bar_chart(dist)

            # Word cloud
            st.markdown("### 词云")
            result_texts = result_df["text"].tolist()
            wc_image = generate_wordcloud(result_texts, max_words=100)
            st.image(wc_image, use_container_width=True)

            # Export
            st.markdown("### 导出结果")
            csv_data = result_df.to_csv(index=False, encoding="utf-8-sig")
            st.download_button(
                "📥 下载 CSV 结果",
                data=csv_data,
                file_name="sentiment_analysis_result.csv",
                mime="text/csv",
            )

            # Save to database
            if st.button("💾 保存全部结果到数据库"):
                db = DatabaseManager(str(PROJECT_ROOT / "database.db"))
                saved = 0
                for r in results:
                    try:
                        db.insert_record(
                            text_content=r["text"],
                            sentiment=r["sentiment"],
                            confidence=r["confidence"],
                        )
                        saved += 1
                    except AppError:
                        pass
                st.success(f"✅ 已保存 {saved}/{len(results)} 条记录到数据库")


if __name__ == "__main__":
    main()
