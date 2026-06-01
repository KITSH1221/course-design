"""Run all crawlers and merge into final dataset."""

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crawler.jd.crawler import crawl_jd_reviews
from crawler.weibo.crawler import crawl_weibo_comments
from crawler.douban.crawler import crawl_douban_reviews
from crawler.merge_dataset import main as merge_main

logger = logging.getLogger(__name__)


def main() -> None:
    """Run all crawlers sequentially, then merge into dataset.csv."""
    project_root = Path(__file__).resolve().parent.parent
    output_dir = Path(__file__).resolve().parent / "output"

    logger.info("=" * 50)
    logger.info("Phase 1: Crawling JD reviews")
    logger.info("=" * 50)
    try:
        jd_df = crawl_jd_reviews(output_dir=output_dir)
        if not jd_df.empty:
            jd_df.to_csv(output_dir / "jd_reviews.csv", index=False, encoding="utf-8-sig")
            logger.info("JD: %d reviews collected", len(jd_df))
        else:
            logger.warning("JD: no reviews collected")
    except Exception as e:
        logger.error("JD crawler failed: %s", e)

    logger.info("=" * 50)
    logger.info("Phase 2: Crawling Weibo comments")
    logger.info("=" * 50)
    try:
        weibo_df = crawl_weibo_comments(output_dir=output_dir)
        if not weibo_df.empty:
            weibo_df.to_csv(output_dir / "weibo_comments.csv", index=False, encoding="utf-8-sig")
            logger.info("Weibo: %d comments collected", len(weibo_df))
        else:
            logger.warning("Weibo: no comments collected")
    except Exception as e:
        logger.error("Weibo crawler failed: %s", e)

    logger.info("=" * 50)
    logger.info("Phase 3: Crawling Douban reviews")
    logger.info("=" * 50)
    try:
        douban_df = crawl_douban_reviews(output_dir=output_dir)
        if not douban_df.empty:
            douban_df.to_csv(output_dir / "douban_reviews.csv", index=False, encoding="utf-8-sig")
            logger.info("Douban: %d reviews collected", len(douban_df))
        else:
            logger.warning("Douban: no reviews collected")
    except Exception as e:
        logger.error("Douban crawler failed: %s", e)

    logger.info("=" * 50)
    logger.info("Phase 4: Merging and cleaning dataset")
    logger.info("=" * 50)
    merge_main()

    logger.info("=" * 50)
    logger.info("All done! Dataset is ready at training/dataset/dataset.csv")
    logger.info("=" * 50)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
