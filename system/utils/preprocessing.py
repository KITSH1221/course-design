"""Lightweight text preprocessing for inference.

Duplicates the cleaning logic from training/preprocess.py
to avoid coupling the Streamlit app to the training module.
"""

import logging
import re
from pathlib import Path

import jieba

logger = logging.getLogger(__name__)


def clean_text(text: str) -> str:
    """Remove URLs, HTML tags, special characters, extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"@\S+", "", text)
    text = re.sub(r"#\S+#", "", text)
    text = re.sub(r"[^一-鿿\w\s.,!?，。！？、]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_stopwords(path: str | Path) -> set[str]:
    """Load stopwords from file, one word per line."""
    path = Path(path)
    if not path.exists():
        logger.warning("Stopwords file not found at %s, using empty set", path)
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def segment_text(text: str) -> list[str]:
    """Jieba cut, return list of words."""
    return list(jieba.cut(text, cut_all=False))


def remove_stopwords(words: list[str], stopwords: set[str]) -> list[str]:
    """Filter out stopwords and single-char tokens."""
    return [w for w in words if w not in stopwords and len(w) > 1]
