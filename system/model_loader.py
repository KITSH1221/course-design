"""Model loading and inference with caching.

Loads fine-tuned models once and reuses them for all predictions.
Supports BERT (primary), BiLSTM, and LSTM models.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from system.utils.preprocessing import (
    clean_text,
    load_stopwords,
    remove_stopwords,
    segment_text,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
STOPWORDS_PATH = PROJECT_ROOT / "training" / "dataset" / "stopwords.txt"

LABEL_MAP: dict[int, str] = {0: "positive", 1: "neutral", 2: "negative"}
LABEL_CN: dict[str, str] = {"positive": "积极", "neutral": "中性", "negative": "消极"}


class ModelLoader:
    """Caches loaded models in memory for efficient inference."""

    def __init__(self) -> None:
        self._models: dict[str, object] = {}
        self._tokenizers: dict[str, object] = {}
        self._vocabs: dict[str, dict[str, int]] = {}
        self._configs: dict[str, dict[str, Any]] = {}
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._stopwords: set[str] | None = None

    def _get_stopwords(self) -> set[str]:
        if self._stopwords is None:
            self._stopwords = load_stopwords(STOPWORDS_PATH)
        return self._stopwords

    def load_bert(self) -> tuple[AutoModelForSequenceClassification, AutoTokenizer]:
        """Load fine-tuned BERT model and tokenizer."""
        if "bert" not in self._models:
            model_dir = SAVED_MODELS_DIR / "bert"
            if not model_dir.exists():
                raise FileNotFoundError(
                    f"BERT model not found at {model_dir}. "
                    "Please run training/train_bert.py first."
                )
            logger.info("Loading BERT model from %s", model_dir)
            self._models["bert"] = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir)
            ).to(self._device)
            self._tokenizers["bert"] = AutoTokenizer.from_pretrained(str(model_dir))
            self._models["bert"].eval()
        return self._models["bert"], self._tokenizers["bert"]

    def load_lstm(self) -> tuple[torch.nn.Module, dict[str, int], dict[str, Any]]:
        """Load LSTM model, vocab, and config."""
        if "lstm" not in self._models:
            model_dir = SAVED_MODELS_DIR / "lstm"
            if not model_dir.exists():
                raise FileNotFoundError(
                    f"LSTM model not found at {model_dir}. "
                    "Please run training/train_lstm.py first."
                )
            logger.info("Loading LSTM model from %s", model_dir)
            checkpoint = torch.load(
                model_dir / "model.pt", map_location=self._device, weights_only=False
            )

            from training.train_lstm import LSTMModel

            cfg = checkpoint["config"]
            model = LSTMModel(
                vocab_size=cfg["vocab_size"],
                embedding_dim=cfg.get("embedding_dim", 300),
                hidden_dim=cfg.get("hidden_dim", 256),
                num_layers=cfg.get("num_layers", 2),
                num_classes=cfg.get("num_classes", 3),
                dropout=cfg.get("dropout", 0.5),
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(self._device)
            model.eval()

            self._models["lstm"] = model
            self._vocabs["lstm"] = checkpoint["vocab"]
            self._configs["lstm"] = cfg
        return self._models["lstm"], self._vocabs["lstm"], self._configs["lstm"]

    def load_bilstm(self) -> tuple[torch.nn.Module, dict[str, int], dict[str, Any]]:
        """Load BiLSTM model, vocab, and config."""
        if "bilstm" not in self._models:
            model_dir = SAVED_MODELS_DIR / "bilstm"
            if not model_dir.exists():
                raise FileNotFoundError(
                    f"BiLSTM model not found at {model_dir}. "
                    "Please run training/train_bilstm.py first."
                )
            logger.info("Loading BiLSTM model from %s", model_dir)
            checkpoint = torch.load(
                model_dir / "model.pt", map_location=self._device, weights_only=False
            )

            from training.train_bilstm import BiLSTMModel

            cfg = checkpoint["config"]
            model = BiLSTMModel(
                vocab_size=cfg["vocab_size"],
                embedding_dim=cfg.get("embedding_dim", 300),
                hidden_dim=cfg.get("hidden_dim", 256),
                num_layers=cfg.get("num_layers", 2),
                num_classes=cfg.get("num_classes", 3),
                dropout=cfg.get("dropout", 0.5),
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(self._device)
            model.eval()

            self._models["bilstm"] = model
            self._vocabs["bilstm"] = checkpoint["vocab"]
            self._configs["bilstm"] = cfg
        return self._models["bilstm"], self._vocabs["bilstm"], self._configs["bilstm"]

    def predict(
        self, text: str, model_name: str = "bert"
    ) -> dict[str, str | float | list[float]]:
        """End-to-end prediction for a single text.

        Args:
            text: Chinese text to analyze.
            model_name: One of 'bert', 'lstm', 'bilstm'.

        Returns:
            dict with keys: sentiment (str), sentiment_cn (str),
            confidence (float), probabilities (list[float]).
        """
        if not text or not text.strip():
            return {
                "sentiment": "neutral",
                "sentiment_cn": "中性",
                "confidence": 0.0,
                "probabilities": [0.33, 0.34, 0.33],
            }

        if model_name == "bert":
            return self._predict_bert(text)
        elif model_name == "bilstm":
            return self._predict_lstm_variant(text, "bilstm")
        else:
            return self._predict_lstm_variant(text, "lstm")

    def predict_batch(
        self, texts: list[str], model_name: str = "bert"
    ) -> list[dict[str, str | float | list[float]]]:
        """Batch prediction for multiple texts."""
        return [self.predict(text, model_name) for text in texts]

    @torch.no_grad()
    def _predict_bert(self, text: str) -> dict[str, str | float | list[float]]:
        """BERT-specific prediction."""
        model, tokenizer = self.load_bert()
        cleaned = clean_text(text)
        if not cleaned:
            cleaned = text.strip()

        encoded = tokenizer(
            cleaned,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded["attention_mask"].to(self._device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx = int(probs.argmax())
        sentiment = LABEL_MAP[pred_idx]
        confidence = float(probs[pred_idx])

        return {
            "sentiment": sentiment,
            "sentiment_cn": LABEL_CN[sentiment],
            "confidence": confidence,
            "probabilities": probs.tolist(),
        }

    @torch.no_grad()
    def _predict_lstm_variant(
        self, text: str, model_type: str
    ) -> dict[str, str | float | list[float]]:
        """LSTM/BiLSTM prediction pipeline.

        Steps: clean -> jieba seg -> remove stopwords -> vocab lookup -> pad -> model.
        """
        if model_type == "bilstm":
            model, vocab, config = self.load_bilstm()
        else:
            model, vocab, config = self.load_lstm()

        max_len = config.get("max_len", 128)
        unk_idx = vocab.get("[UNK]", 1)

        # Preprocess
        cleaned = clean_text(text)
        if not cleaned:
            cleaned = text.strip()
        tokens = segment_text(cleaned)
        tokens = remove_stopwords(tokens, self._get_stopwords())

        # Tokenize
        indices = [vocab.get(t, unk_idx) for t in tokens[:max_len]]
        input_tensor = torch.zeros((1, max_len), dtype=torch.long).to(self._device)
        input_tensor[0, : len(indices)] = torch.tensor(indices, dtype=torch.long)

        # Predict
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_idx = int(probs.argmax())
        sentiment = LABEL_MAP[pred_idx]
        confidence = float(probs[pred_idx])

        return {
            "sentiment": sentiment,
            "sentiment_cn": LABEL_CN[sentiment],
            "confidence": confidence,
            "probabilities": probs.tolist(),
        }


# Global singleton for Streamlit session caching
model_loader = ModelLoader()
