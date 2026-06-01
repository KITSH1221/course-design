"""Preprocessing pipeline for Chinese sentiment analysis.

Steps: text cleaning -> jieba segmentation -> stopword removal ->
label encoding -> vocab building (LSTM/BiLSTM) / BERT tokenization ->
tokenize & pad -> 70/20/10 train/val/test split.
"""

import json
import logging
import re
from pathlib import Path
from typing import Tuple

import jieba
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer

logger = logging.getLogger(__name__)

LABEL_MAP: dict[str, int] = {"positive": 0, "neutral": 1, "negative": 2}
IDX_TO_LABEL: dict[int, str] = {v: k for k, v in LABEL_MAP.items()}


def clean_text(text: str) -> str:
    """Remove URLs, HTML tags, special characters, extra whitespace.

    Keeps Chinese characters, letters, digits, and basic punctuation.
    """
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
        stopwords = {line.strip() for line in f if line.strip()}
    logger.info("Loaded %d stopwords from %s", len(stopwords), path)
    return stopwords


def segment_text(text: str) -> list[str]:
    """Jieba cut, return list of words."""
    return list(jieba.cut(text, cut_all=False))


def remove_stopwords(words: list[str], stopwords: set[str]) -> list[str]:
    """Filter out stopwords and single-char tokens."""
    return [w for w in words if w not in stopwords and len(w) > 1]


def encode_labels(labels: list[str]) -> np.ndarray:
    """Map 'positive'->0, 'neutral'->1, 'negative'->2."""
    return np.array([LABEL_MAP.get(str(lbl).strip().lower(), 1) for lbl in labels])


def split_dataset(
    texts: list[str],
    labels: np.ndarray,
    train_r: float = 0.7,
    val_r: float = 0.2,
    test_r: float = 0.1,
    random_state: int = 42,
) -> Tuple[list[str], list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Stratified split preserving label distribution."""
    assert abs(train_r + val_r + test_r - 1.0) < 1e-6

    texts_arr = np.array(texts)
    indices = np.arange(len(texts_arr))

    train_idx, temp_idx, y_train, y_temp = train_test_split(
        indices, labels, test_size=(val_r + test_r), stratify=labels, random_state=random_state
    )
    val_idx, test_idx, y_val, y_test = train_test_split(
        temp_idx, y_temp, test_size=(test_r / (val_r + test_r)), stratify=y_temp, random_state=random_state
    )

    logger.info(
        "Split: train=%d, val=%d, test=%d",
        len(train_idx), len(val_idx), len(test_idx),
    )
    return (
        texts_arr[train_idx].tolist(),
        texts_arr[val_idx].tolist(),
        texts_arr[test_idx].tolist(),
        y_train,
        y_val,
        y_test,
    )


def build_vocab(token_lists: list[list[str]], min_freq: int = 2) -> dict[str, int]:
    """Build word-to-index vocabulary.

    Reserve: 0=PAD, 1=UNK.
    """
    word_counts: dict[str, int] = {}
    for tokens in token_lists:
        for token in tokens:
            word_counts[token] = word_counts.get(token, 0) + 1

    vocab: dict[str, int] = {"[PAD]": 0, "[UNK]": 1}
    idx = 2
    for word, count in sorted(word_counts.items(), key=lambda x: -x[1]):
        if count >= min_freq:
            vocab[word] = idx
            idx += 1

    logger.info("Built vocab: %d words (min_freq=%d)", len(vocab), min_freq)
    return vocab


def tokenize_and_pad(
    token_lists: list[list[str]],
    vocab: dict[str, int],
    max_len: int = 128,
) -> torch.Tensor:
    """Convert words to indices, pad/truncate to max_len."""
    result = torch.zeros((len(token_lists), max_len), dtype=torch.long)
    unk_idx = vocab.get("[UNK]", 1)

    for i, tokens in enumerate(token_lists):
        indices = [vocab.get(t, unk_idx) for t in tokens[:max_len]]
        result[i, : len(indices)] = torch.tensor(indices, dtype=torch.long)

    return result


def tokenize_bert(
    texts: list[str],
    tokenizer: BertTokenizer,
    max_len: int = 128,
) -> dict[str, torch.Tensor]:
    """Tokenize texts with BERT tokenizer, return input_ids and attention_mask."""
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
    }


def run_pipeline(dataset_csv: str, max_samples: int = 0) -> None:
    """Full preprocessing pipeline.

    1. Load dataset CSV
    2. Clean, segment, remove stopwords
    3. Build vocab for LSTM/BiLSTM
    4. Tokenize with BERT tokenizer
    5. Split into train/val/test
    6. Save all processed tensors

    Args:
        dataset_csv: Path to the dataset CSV file.
        max_samples: If > 0, randomly sample this many records (speeds up training).
    """
    dataset_path = Path(dataset_csv)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    project_root = dataset_path.parent.parent.parent
    processed_dir = dataset_path.parent / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    stopwords_path = dataset_path.parent / "stopwords.txt"

    logger.info("Loading dataset from %s", dataset_path)
    df = pd.read_csv(dataset_path, encoding="utf-8-sig")
    logger.info("Loaded %d records", len(df))

    if max_samples > 0 and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        logger.info("Sampled %d records for faster training", max_samples)

    # Step 1: Clean text
    logger.info("Cleaning text...")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].apply(clean_text)
    df = df[df["text"].str.len() >= 2].reset_index(drop=True)
    texts = df["text"].tolist()

    # Step 2: Jieba segmentation
    logger.info("Segmenting with jieba...")
    tokenized = [list(jieba.cut(t, cut_all=False)) for t in texts]

    # Step 3: Remove stopwords
    logger.info("Removing stopwords...")
    stopwords = load_stopwords(stopwords_path)
    tokenized_nosw = [remove_stopwords(tokens, stopwords) for tokens in tokenized]

    # Step 4: Encode labels
    labels = encode_labels(df["label"].tolist())

    # Step 5: Split (use original texts for BERT, tokenized for LSTM/BiLSTM)
    (train_txt, val_txt, test_txt,
     train_labels, val_labels, test_labels) = split_dataset(texts, labels)

    (train_tok, val_tok, test_tok,
     _, _, _) = split_dataset(
        [" ".join(t) for t in tokenized_nosw], labels
    )

    # Re-derive tokenized lists for each split
    train_tokenized = [t.split() for t in train_tok]
    val_tokenized = [t.split() for t in val_tok]
    test_tokenized = [t.split() for t in test_tok]

    # Step 6: Build vocab from training data
    logger.info("Building vocabulary...")
    vocab = build_vocab(train_tokenized, min_freq=2)
    vocab_path = processed_dir / "vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    logger.info("Vocab saved to %s", vocab_path)

    # Step 7: Tokenize & pad for LSTM/BiLSTM
    logger.info("Tokenizing and padding (LSTM/BiLSTM)...")
    max_len = 128
    torch.save(tokenize_and_pad(train_tokenized, vocab, max_len), processed_dir / "train_ids.pt")
    torch.save(tokenize_and_pad(val_tokenized, vocab, max_len), processed_dir / "val_ids.pt")
    torch.save(tokenize_and_pad(test_tokenized, vocab, max_len), processed_dir / "test_ids.pt")

    # Step 8: BERT tokenization
    logger.info("Tokenizing with BERT tokenizer...")
    bert_tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")
    bert_train = tokenize_bert(train_txt, bert_tokenizer, max_len)
    bert_val = tokenize_bert(val_txt, bert_tokenizer, max_len)
    bert_test = tokenize_bert(test_txt, bert_tokenizer, max_len)

    torch.save(bert_train, processed_dir / "train_bert.pt")
    torch.save(bert_val, processed_dir / "val_bert.pt")
    torch.save(bert_test, processed_dir / "test_bert.pt")

    # Step 9: Save labels
    torch.save(torch.tensor(train_labels, dtype=torch.long), processed_dir / "train_labels.pt")
    torch.save(torch.tensor(val_labels, dtype=torch.long), processed_dir / "val_labels.pt")
    torch.save(torch.tensor(test_labels, dtype=torch.long), processed_dir / "test_labels.pt")

    # Save label map
    with open(processed_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, ensure_ascii=False)

    logger.info("Preprocessing complete! All files saved to %s", processed_dir)


if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Preprocess Chinese sentiment dataset")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Max records to use (0 = use all). Smaller values speed up training.",
    )
    args = parser.parse_args()

    dataset_csv = Path(__file__).resolve().parent / "dataset" / "dataset.csv"
    run_pipeline(str(dataset_csv), max_samples=args.max_samples)
