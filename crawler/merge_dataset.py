"""Merge, clean, and balance crawled datasets into final dataset.csv."""

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

MIN_PER_LABEL = 2000
LABELS = ["positive", "neutral", "negative"]
LABEL_ALIASES = {
    "正面": "positive",
    "积极": "positive",
    "positive": "positive",
    "pos": "positive",
    "中性": "neutral",
    "neutral": "neutral",
    "neu": "neutral",
    "负面": "negative",
    "消极": "negative",
    "negative": "negative",
    "neg": "negative",
}


def normalize_dataset_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize supported dataset schemas to text/label."""
    if {"text", "label"}.issubset(df.columns):
        result = df[["text", "label"]].copy()
    elif {"comment_text", "sentiment_label"}.issubset(df.columns):
        result = df[["comment_text", "sentiment_label"]].rename(
            columns={"comment_text": "text", "sentiment_label": "label"}
        )
    else:
        logger.warning("Skipping dataset with unsupported columns: %s", list(df.columns))
        return pd.DataFrame(columns=["text", "label"])

    result["label"] = result["label"].apply(normalize_label)
    return result


def normalize_label(label: object) -> str:
    value = str(label).strip().lower()
    return LABEL_ALIASES.get(value, value)


def load_raw_csvs(output_dir: Path) -> list[pd.DataFrame]:
    """Load supported CSV files from the output directory."""
    dfs: list[pd.DataFrame] = []
    for csv_path in sorted(output_dir.glob("*.csv")):
        logger.info("Loading %s", csv_path)
        try:
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
            if df.empty:
                logger.warning("Skipping empty file: %s", csv_path)
                continue
            df = normalize_dataset_columns(df)
            if df.empty:
                continue
            dfs.append(df)
        except Exception as e:
            logger.warning("Skipping invalid file %s: %s", csv_path, e)
            continue
    return dfs


def clean_text(text: str) -> str:
    """Remove special characters, URLs, extra whitespace from text."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"#\S+#", "", text)
    text = re.sub(r"[^一-鿿\w\s.,!?，。！？、]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicates, drop NaN/empty, clean text, enforce min length."""
    df = df.dropna(subset=["text", "label"])
    df = df.drop_duplicates(subset=["text"])
    df["text"] = df["text"].apply(clean_text)
    df = df[df["text"].str.len() >= 2]
    df = df[df["label"].isin(LABELS)]
    logger.info("After cleaning: %d records", len(df))
    return df


def balance_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure at least MIN_PER_LABEL samples per class.

    If a class has fewer than MIN_PER_LABEL, keep all.
    If more, random-sample down to keep classes roughly balanced.
    """
    balanced_parts: list[pd.DataFrame] = []
    label_counts: dict[str, int] = {}

    for label in LABELS:
        sub = df[df["label"] == label]
        count = len(sub)
        label_counts[label] = count
        logger.info("Label '%s': %d records", label, count)
        balanced_parts.append(sub)

    # Find the minimum count (but at least MIN_PER_LABEL)
    target = max(min(label_counts.values()), MIN_PER_LABEL)

    result_parts: list[pd.DataFrame] = []
    for label, part in zip(LABELS, balanced_parts):
        if len(part) > target:
            part = part.sample(n=target, random_state=42)
        result_parts.append(part)

    result = pd.concat(result_parts, ignore_index=True)
    result = result.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    logger.info("Balanced dataset: %d records (%d per class)", len(result), target)
    return result


def main() -> None:
    """Load raw CSVs, clean, balance, and save final dataset.csv."""
    project_root = Path(__file__).resolve().parent.parent
    output_dirs = [project_root / "crawler" / "output", project_root / "data"]
    dataset_dir = project_root / "training" / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    csvs: list[pd.DataFrame] = []
    for output_dir in output_dirs:
        if output_dir.exists():
            csvs.extend(load_raw_csvs(output_dir))
    if not csvs:
        logger.warning("No supported CSV files found. Generating demo dataset.")
        df = _generate_demo_dataset()
    else:
        df = pd.concat(csvs, ignore_index=True)
        df = clean_dataset(df)
        df = balance_dataset(df)

    output_path = dataset_dir / "dataset.csv"
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logger.info("Final dataset saved to %s (%d records)", output_path, len(df))

    # Print distribution
    for label in LABELS:
        count = len(df[df["label"] == label])
        logger.info("  %s: %d", label, count)


def _generate_demo_dataset() -> pd.DataFrame:
    """Generate a demo dataset when no crawled data is available.

    Uses built-in sentiment-bearing Chinese sentences so the pipeline
    is immediately runnable for development and testing.
    """
    positive_texts = [
        "这个产品质量非常好，很满意", "物流很快，包装很严实", "性价比很高，推荐购买",
        "客服态度很好，非常耐心", "用了几天感觉不错", "外观很漂亮，做工精细",
        "功能很强大，很实用", "比实体店便宜多了", "送货上门很快", "质量杠杠的",
        "非常满意这次购物体验", "颜色很正，没有色差", "手感很好，很舒服",
        "安装简单，使用方便", "物超所值，值得购买", "家人很喜欢", "第二次购买了",
        "声音效果很好", "画面清晰度很高", "电池续航不错", "操作很简单",
        "材质很好没有异味", "大小合适", "卖家发货很快", "好评好评",
        "用了一个月了没出问题", "颜值很高", "做工很好没有瑕疵",
        "非常适合日常使用", "价格实惠质量好", "朋友推荐的真不错",
        "太喜欢了", "买给父母的他们说好用", "不错不错味道好极了",
        "值得入手不后悔", "强烈推荐给大家", "完美的一次购物",
        "看起来很高级", "实用性强", "这个价位能买到这样的品质很划算",
        "京东自营就是快", "包装精美", "用起来很流畅不卡顿",
        "拍照效果很好", "屏幕显示效果好", "售后服务很到位",
        "买了好几次了这个牌子", "给公司采购的同事都说好", "满意满意非常满意",
        "简单大方很适合办公", "很轻便携带方便", "这个设计真的很人性化",
        "感觉比之前用的好多了", "虽然有点贵但是值", "好用到爆",
    ]

    neutral_texts = [
        "还行吧，一般般", "没有什么特别的", "还可以，就那样",
        "普普通通", "中规中矩", "跟其他牌子差不多", "正常使用没感觉",
        "没发现什么特别的", "就这样吧", "一般", "不算好也不算差",
        "能用就行", "差不多吧", "不好不坏", "也就那样", "还可以接受",
        "没什么问题", "基本符合预期", "还算可以", "一般般吧",
        "还凑合", "马马虎虎", "凑合着用", "说不上好也说不差",
        "跟预想的差不多", "不过不失", "暂时没发现优缺点",
        "平均水平", "不算惊喜也不算失望", "质量对得起这个价格",
        "无功无过", "能用", "感觉一般", "比较普通的产品",
        "正常水平吧", "一般般没什么感觉", "算是还可以",
        "普普通通没什么亮点", "还行不算差", "及格线水平",
        "没有宣传的那么好", "用着还行", "还可以吧",
        "说不出什么特别的", "看起来一般", "就性价比来说还行",
        "办公用够了", "不算特别出彩", "基础功能可以",
        "满足日常需求", "凑合", "颜值一般般",
    ]

    negative_texts = [
        "质量太差了，很失望", "物流慢得要命", "收到的商品跟描述不符",
        "客服态度很差", "用了几天就坏了", "做工粗糙有瑕疵",
        "不值这个价格", "味道很大不敢用", "体验很糟糕", "太差了",
        "后悔买了", "确实不太好用", "发货速度太慢", "东西是坏的",
        "包装破了东西散了", "颜色不对", "尺寸偏小", "噪音很大",
        "功能不好用", "非常不满意", "退货了", "太失望了",
        "电池不耐用", "反应太慢卡顿", "塑料感很强",
        "一分钱一分货不能要求太多", "不会回购", "体验感极差",
        "不要买", "太差了太差了", "根本不值这个价",
        "漏液了包装也破了", "用了没多久就不能用了", "很差的一次购物",
        "屏幕有坏点", "售后很麻烦", "信号不稳定", "不推荐",
        "太廉价了", "发错货了", "做工太粗糙", "用了过敏",
        "非常难用", "再也不会买了", "质量不过关", "实物和图片差距很大",
        "客服敷衍了事", "不防水", "买了就降价", "用起来很复杂",
        "差评差评", "太坑了",
    ]

    records: list[dict[str, str]] = []
    records.extend({"text": t, "label": "positive"} for t in positive_texts)
    records.extend({"text": t, "label": "neutral"} for t in neutral_texts)
    records.extend({"text": t, "label": "negative"} for t in negative_texts)

    logger.info(
        "Generated demo dataset: %d positive, %d neutral, %d negative",
        len(positive_texts),
        len(neutral_texts),
        len(negative_texts),
    )
    return pd.DataFrame(records)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
