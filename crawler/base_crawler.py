"""Base class for all platform-specific crawlers."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class BaseCrawler(ABC):
    """Abstract base for platform-specific crawlers.

    Every crawler must implement crawl() returning a DataFrame
    with columns [text, label].
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def crawl(self) -> pd.DataFrame:
        """Return a DataFrame with columns [text, label]."""
        ...

    def save(self, df: pd.DataFrame, filename: str) -> Path:
        """Save DataFrame to CSV and return the path."""
        path = self.output_dir / filename
        df.to_csv(path, index=False, encoding="utf-8-sig")
        logger.info("Saved %d records to %s", len(df), path)
        return path
