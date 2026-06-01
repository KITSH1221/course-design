"""Douban movie/book review crawler using Requests + BeautifulSoup."""

import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

DOUBAN_MOVIE_URL = "https://movie.douban.com/subject/{}/reviews"
DOUBAN_BOOK_URL = "https://book.douban.com/subject/{}/reviews"

# Popular movies and books on Douban (subject IDs)
MOVIE_IDS = [
    "1292052",  # The Shawshank Redemption
    "1291546",  # Farewell My Concubine
    "1292720",  # Titanic
    "1295644",  # This Is Not a Burger
    "1292064",  # The Truman Show
]
BOOK_IDS = [
    "1007305",  # The Kite Runner
    "1022053",  # To Live
    "1084336",  # Fortress Besieged
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9",
}


def _map_rating_to_label(rating: int) -> str:
    """Map Douban 1-5 star rating to sentiment label."""
    if rating >= 4:
        return "positive"
    elif rating == 3:
        return "neutral"
    else:
        return "negative"


def _clean_review_text(text: str) -> str:
    """Clean review text: remove extra whitespace and special characters."""
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"[^一-鿿\w\s.,!?，。！？、]", "", text)
    return text


def crawl_douban_reviews(
    output_dir: Path,
    max_per_subject: int = 300,
    delay: float = 2.0,
) -> pd.DataFrame:
    """Crawl Douban movie and book reviews.

    Extracts review text and star rating from review pages.
    Returns [text, label] DataFrame.
    """
    output_dir = Path(output_dir)
    all_reviews: list[dict[str, str]] = []

    all_subjects = [
        (DOUBAN_MOVIE_URL, mid, "movie") for mid in MOVIE_IDS
    ] + [
        (DOUBAN_BOOK_URL, bid, "book") for bid in BOOK_IDS
    ]

    for url_template, subject_id, subject_type in all_subjects:
        logger.info("Crawling Douban %s: %s", subject_type, subject_id)
        collected = 0

        for start in range(0, max_per_subject, 20):
            url = url_template.format(subject_id)
            params: dict[str, str | int] = {"start": start, "limit": 20}

            try:
                resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
                if resp.status_code == 403:
                    logger.warning("Douban returned 403 for %s, may need cookies", subject_id)
                    break
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")

                review_divs = soup.select(".review-item")
                if not review_divs:
                    break

                for div in review_divs:
                    text_el = div.select_one(".review-content")
                    rating_el = div.select_one(".main-title-rating")

                    if not text_el:
                        continue

                    text = _clean_review_text(text_el.get_text(strip=True))
                    if len(text) < 5:
                        continue

                    rating = 3  # default neutral
                    if rating_el:
                        title = rating_el.get("title", "")
                        match = re.search(r"(\d)", title)
                        if match:
                            rating = int(match.group(1))

                    label = _map_rating_to_label(rating)
                    all_reviews.append({"text": text, "label": label})
                    collected += 1

                    if collected >= max_per_subject:
                        break

                time.sleep(delay)

            except requests.RequestException as e:
                logger.warning("Request failed for %s %s: %s", subject_type, subject_id, e)
                break

    df = pd.DataFrame(all_reviews)
    df = df.drop_duplicates(subset=["text"])
    logger.info("Douban crawler collected %d reviews total", len(df))
    return df


def main() -> None:
    """Entry point for standalone Douban crawling."""
    output_dir = Path(__file__).resolve().parent.parent / "output"
    df = crawl_douban_reviews(output_dir=output_dir)
    path = output_dir / "douban_reviews.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("Saved Douban reviews to %s", path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
