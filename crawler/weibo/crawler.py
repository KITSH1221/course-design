"""Weibo comment crawler using Requests + BeautifulSoup."""

import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

WEIBO_SEARCH_URL = "https://s.weibo.com/weibo"

# Positive/neutral/negative keywords to search
KEYWORD_GROUPS: dict[str, list[str]] = {
    "positive": ["太好了", "很喜欢", "真不错", "太棒了", "开心", "好评"],
    "neutral": ["一般般", "还行吧", "还可以", "不好不坏", "也就那样"],
    "negative": ["太差了", "失望", "差评", "不好用", "生气", "投诉"],
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def _clean_weibo_text(text: str) -> str:
    """Clean Weibo post text: remove URLs, hashtags, @mentions, emoji brackets."""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"#\S+#", "", text)
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"\[.*?\]", "", text)  # emoji placeholders
    text = re.sub(r"\s+", " ", text).strip()
    return text


def crawl_weibo_comments(
    output_dir: Path,
    max_per_keyword: int = 300,
    delay: float = 2.0,
) -> pd.DataFrame:
    """Crawl Weibo posts matching sentiment keywords.

    Searches Weibo for each keyword and collects post text.
    Labels are determined by the keyword group being searched.
    Returns [text, label] DataFrame.
    """
    output_dir = Path(output_dir)
    all_posts: list[dict[str, str]] = []

    for label, keywords in KEYWORD_GROUPS.items():
        for keyword in keywords:
            logger.info("Searching Weibo for: %s (label: %s)", keyword, label)
            params = {"q": keyword, "typeall": "1", "suball": "1", "page": 1}

            for page_num in range(1, 6):  # 5 pages per keyword
                params["page"] = page_num
                try:
                    resp = requests.get(
                        WEIBO_SEARCH_URL,
                        params=params,
                        headers=HEADERS,
                        timeout=15,
                    )
                    resp.raise_for_status()
                    soup = BeautifulSoup(resp.text, "html.parser")

                    cards = soup.select(".card-wrap")
                    for card in cards:
                        text_el = card.select_one(".txt")
                        if not text_el:
                            continue
                        text = _clean_weibo_text(text_el.get_text(strip=True))
                        if len(text) < 4:
                            continue
                        all_posts.append({"text": text, "label": label})

                        if len([p for p in all_posts if p["label"] == label]) >= max_per_keyword:
                            break

                    time.sleep(delay)

                except requests.RequestException as e:
                    logger.warning("Request failed for keyword '%s' page %d: %s", keyword, page_num, e)
                    continue

    df = pd.DataFrame(all_posts)
    df = df.drop_duplicates(subset=["text"])
    logger.info("Weibo crawler collected %d posts total", len(df))
    return df


def main() -> None:
    """Entry point for standalone Weibo crawling."""
    output_dir = Path(__file__).resolve().parent.parent / "output"
    df = crawl_weibo_comments(output_dir=output_dir)
    path = output_dir / "weibo_comments.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("Saved Weibo comments to %s", path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
