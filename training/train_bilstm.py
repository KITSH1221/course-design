"""BiLSTM model training for Chinese sentiment analysis.

BiLSTM serves as the comparison model against LSTM.
Reuses Trainer and EarlyStopping from train_lstm.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any

# Add project root to Python path for direct script execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from training.train_lstm import Trainer, EarlyStopping

logger = logging.getLogger(__name__)


class BiLSTMModel(nn.Module):
    """Bidirectional LSTM for 3-class sentiment classification.

    Architecture: Embedding -> BiLSTM -> Dropout -> Linear -> Softmax
    Final hidden dim is hidden_dim * 2 (concatenation of both directions).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.5,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # hidden_dim * 2 because of bidirectional concatenation
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        lstm_out, (h_n, _) = self.lstm(embedded)
        # Concatenate final hidden states from both directions
        # h_n shape: (num_layers * 2, batch, hidden_dim)
        forward_hidden = h_n[-2]  # last forward layer
        backward_hidden = h_n[-1]  # last backward layer
        combined = torch.cat((forward_hidden, backward_hidden), dim=1)
        dropped = self.dropout(combined)
        logits = self.fc(dropped)
        return logits


def save_model(
    model: nn.Module,
    vocab: dict[str, int],
    config: dict[str, Any],
    save_dir: Path,
) -> None:
    """Save model, vocab, and config for deployment."""
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "config": config,
        "label_map": {0: "positive", 1: "neutral", 2: "negative"},
    }
    torch.save(checkpoint, save_dir / "model.pt")
    with open(save_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({**config, "label_map": checkpoint["label_map"]}, f, ensure_ascii=False, indent=2)

    with open(save_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    logger.info("Model saved to %s", save_dir)


def main() -> None:
    """Load preprocessed data, train BiLSTM, and save model."""
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "training" / "dataset" / "processed"

    train_ids = torch.load(processed_dir / "train_ids.pt", weights_only=False)
    val_ids = torch.load(processed_dir / "val_ids.pt", weights_only=False)
    train_labels = torch.load(processed_dir / "train_labels.pt", weights_only=False)
    val_labels = torch.load(processed_dir / "val_labels.pt", weights_only=False)
    logger.info("Train: %d, Val: %d", len(train_ids), len(val_ids))

    batch_size = 128
    num_workers = 4
    train_loader = DataLoader(
        TensorDataset(train_ids, train_labels), batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_ids, val_labels), batch_size=batch_size,
        num_workers=num_workers, pin_memory=True,
    )

    with open(processed_dir / "vocab.json", "r", encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)

    vocab_size = len(vocab)
    config = {
        "vocab_size": vocab_size,
        "embedding_dim": 300,
        "hidden_dim": 256,
        "num_layers": 2,
        "num_classes": 3,
        "dropout": 0.5,
        "max_len": 128,
        "model_type": "bilstm",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiLSTMModel(
        vocab_size=vocab_size,
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
    )
    logger.info("BiLSTM model: %d parameters", sum(p.numel() for p in model.parameters()))

    trainer = Trainer(
        model=model,
        device=device,
        lr=2e-4,
        weight_decay=1e-5,
        max_grad_norm=1.0,
        patience=5,
        checkpoint_dir=str(project_root / "training" / "checkpoints" / "bilstm"),
    )

    trainer.fit(train_loader, val_loader, epochs=50)

    if trainer.best_model_path and trainer.best_model_path.exists():
        best_ckpt = torch.load(trainer.best_model_path, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])

    save_model(model, vocab, config, project_root / "saved_models" / "bilstm")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
