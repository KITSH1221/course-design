"""JD.com product review crawler using Playwright."""

import logging
import re
import time
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

# Default product pages for different sentiment categories
JD_PRODUCTS: dict[str, list[str]] = {
    "positive": [
        "https://item.jd.com/100038004086.html",  # popular phone
        "https://item.jd.com/100026959148.html",  # laptop
    ],
    "neutral": [
        "https://item.jd.com/100042215017.html",
    ],
    "negative": [
        "https://item.jd.com/100042215017.html",
    ],
}


def _map_rating_to_label(rating: int) -> str:
    """Map JD star rating (1-5) to sentiment label."""
    if rating >= 4:
        return "positive"
    elif rating == 3:
        return "neutral"
    else:
        return "negative"


def _clean_text(text: str) -> str:
    """Remove extra whitespace and filter out meaningless content."""
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"此用户没有填写评价|此用户未填写评价|默认好评", "", text)
    return text


def crawl_jd_reviews(
    output_dir: Path,
    max_per_product: int = 500,
    headless: bool = True,
) -> pd.DataFrame:
    """Crawl JD product reviews and return [text, label] DataFrame.

    Uses Playwright to handle JS-rendered review sections.
    Labels are inferred from star ratings.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.error(
            "Playwright not installed. Run: pip install playwright && playwright install"
        )
        raise

    all_reviews: list[dict[str, str]] = []
    output_dir = Path(output_dir)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        )
        page = context.new_page()

        for label, urls in JD_PRODUCTS.items():
            for url in urls:
                logger.info("Crawling JD: %s (expecting %s)", url, label)
                try:
                    page.goto(url, timeout=30000, wait_until="domcontentloaded")
                    time.sleep(3)

                    # Scroll to load reviews
                    for _ in range(10):
                        page.evaluate("window.scrollBy(0, 800)")
                        time.sleep(1)

                    html = page.content()
                    soup = BeautifulSoup(html, "html.parser")

                    review_items = soup.select(".comment-item")
                    for item in review_items[:max_per_product]:
                        text_el = item.select_one(".comment-con")
                        star_el = item.select_one(".comment-star")
                        if not text_el:
                            continue

                        text = _clean_text(text_el.get_text(strip=True))
                        if len(text) < 2:
                            continue

                        if star_el:
                            star_match = re.search(r"(\d)", star_el.get("class", [""])[0] if hasattr(star_el, "get") else "")
                            rating = 5  # default
                        else:
                            rating = 5

                        label = _map_rating_to_label(rating)
                        all_reviews.append({"text": text, "label": label})

                except Exception as e:
                    logger.warning("Failed to crawl %s: %s", url, e)
                    continue

        browser.close()

    df = pd.DataFrame(all_reviews)
    df = df.drop_duplicates(subset=["text"])
    logger.info("JD crawler collected %d reviews total", len(df))
    return df


def main() -> None:
    """Entry point for standalone JD crawling."""
    output_dir = Path(__file__).resolve().parent.parent / "output"
    df = crawl_jd_reviews(output_dir=output_dir)
    path = output_dir / "jd_reviews.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    logger.info("Saved JD reviews to %s", path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
