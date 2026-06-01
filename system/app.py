"""Main Streamlit application entry point.

Multi-page app for Chinese Sentiment Analysis.
Pages are auto-discovered from system/pages/ directory.
"""

import logging
import sys
from pathlib import Path

import streamlit as st

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Configure and launch the Streamlit app."""
    st.set_page_config(
        page_title="中文情感分析系统",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Sidebar
    with st.sidebar:
        st.title("📊 中文情感分析系统")
        st.markdown("---")
        st.markdown(
            """
            **基于 NLP 的中文情感分析系统**

            支持功能：
            - 📝 单文本情感分析
            - 📦 批量文件分析
            - 📊 统计仪表盘
            - 📋 历史记录查询

            ---
            """
        )
        st.info(
            "使用 BERT-base-Chinese 模型\n"
            "支持三种情感类别：积极、中性、消极"
        )

    # Home page content
    st.title("欢迎使用中文情感分析系统")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(label="支持模型", value="3 个")
    with col2:
        st.metric(label="情感类别", value="3 种")
    with col3:
        st.metric(label="分析速度", value="< 1 秒")

    st.markdown("---")

    st.markdown(
        """
        ### 快速开始

        1. **情感分析** - 在左侧导航选择「📝 情感分析」，输入中文文本进行分析
        2. **批量分析** - 上传 CSV 文件，一次性分析多条文本
        3. **统计仪表盘** - 查看历史分析数据的统计图表和词云
        4. **历史记录** - 查询、筛选和导出过往的分析记录

        ### 技术栈

        - **深度学习框架**: PyTorch
        - **预训练模型**: BERT-base-Chinese
        - **前端框架**: Streamlit
        - **数据库**: SQLite
        - **可视化**: Plotly + WordCloud
        """
    )


if __name__ == "__main__":
    main()
