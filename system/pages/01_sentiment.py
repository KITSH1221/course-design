"""Page 1: Single-text sentiment analysis."""

import logging
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from system.model_loader import model_loader
from system.database.db_manager import DatabaseManager, AppError

logger = logging.getLogger(__name__)

MODEL_CHOICES = {
    "BERT (推荐)": "bert",
    "BiLSTM": "bilstm",
    "LSTM": "lstm",
}

LABEL_EMOJI: dict[str, str] = {
    "positive": "😊",
    "neutral": "😐",
    "negative": "😞",
}


def render_sentiment_result(result: dict) -> None:
    """Display sentiment analysis result."""
    sentiment = result["sentiment"]
    sentiment_cn = result.get("sentiment_cn", sentiment)
    confidence = result["confidence"]
    probs = result["probabilities"]

    st.markdown("---")
    st.subheader("分析结果")

    # Main result
    col1, col2, col3 = st.columns(3)
    with col1:
        emoji = LABEL_EMOJI.get(sentiment, "")
        st.metric(
            "情感类别",
            f"{emoji} {sentiment_cn}",
        )
    with col2:
        st.metric(
            "置信度",
            f"{confidence:.2%}",
            delta=f"{confidence*100:.1f}%" if confidence > 0.5 else None,
        )
    with col3:
        color = {"积极": "green", "中性": "orange", "消极": "red"}.get(sentiment_cn, "grey")
        st.markdown(
            f"<h2 style='text-align: center; color: {color};'>{emoji}</h2>",
            unsafe_allow_html=True,
        )

    # Probability bars
    st.markdown("### 各类别概率")
    prob_df = {
        "类别": ["积极 😊", "中性 😐", "消极 😞"],
        "概率": probs,
    }
    st.bar_chart(
        data={k: v for k, v in zip(prob_df["类别"], prob_df["概率"])},
        use_container_width=True,
    )

    # Detailed probabilities
    cols = st.columns(3)
    for i, (label, prob) in enumerate(zip(["积极", "中性", "消极"], probs)):
        with cols[i]:
            st.metric(label, f"{prob:.2%}")


def main() -> None:
    st.title("📝 情感分析")
    st.markdown("输入中文文本，获取情感分析结果（积极/中性/消极）")
    st.markdown("---")

    # Model selection
    model_choice = st.selectbox(
        "选择模型",
        list(MODEL_CHOICES.keys()),
        index=0,
        help="BERT 精度最高，BiLSTM/LSTM 速度更快",
    )
    model_name = MODEL_CHOICES[model_choice]

    # Text input
    text = st.text_area(
        "输入文本",
        height=180,
        placeholder="请输入要分析的中文文本...\n\n例如：这个产品质量非常好，值得推荐！",
        key="input_text",
    )

    # Quick examples
    with st.expander("💡 快捷示例"):
        examples = {
            "积极示例": "这家店的商品质量太好了，物流也很快，客服态度非常热情，下次还会再来购买的！",
            "中性示例": "还行吧，一般般，算是可以接受的水平，没有什么特别的惊喜。",
            "消极示例": "太失望了，质量很差，用了没几天就坏了，态度也不好，完全不值这个价格。",
        }
        cols = st.columns(len(examples))
        for i, (label, example) in enumerate(examples.items()):
            with cols[i]:
                if st.button(label, key=f"example_{i}"):
                    st.session_state.input_text = example
                    st.rerun()

    # Character count
    if text:
        st.caption(f"已输入 {len(text)} 个字符")

    # Analyze button
    col1, col2 = st.columns([1, 3])
    with col1:
        analyze_btn = st.button("🔍 开始分析", type="primary", use_container_width=True)

    if analyze_btn:
        if not text or not text.strip():
            st.warning("⚠️ 请输入文本内容")
            return

        try:
            with st.spinner("正在分析中，请稍候..."):
                result = model_loader.predict(text, model_name)

            render_sentiment_result(result)

            # Save to database
            try:
                db = DatabaseManager(
                    str(PROJECT_ROOT / "database.db")
                )
                record_id = db.insert_record(
                    text_content=text,
                    sentiment=result["sentiment"],
                    confidence=result["confidence"],
                )
                st.success(f"✅ 分析结果已保存（记录 ID: {record_id}）")
            except AppError as e:
                st.warning(f"⚠️ 结果保存失败: {e.message}")
                logger.warning("Failed to save record: %s", e)

        except FileNotFoundError as e:
            st.error(f"❌ 模型未找到: {e}")
            st.info("请先运行训练脚本生成模型文件。")
        except Exception as e:
            st.error(f"❌ 分析失败: {e}")
            logger.error("Prediction error: %s", e, exc_info=True)


if __name__ == "__main__":
    main()
