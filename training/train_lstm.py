"""LSTM model training for Chinese sentiment analysis.

Implements LSTMModel, Trainer, and EarlyStopping.
LSTM serves as the baseline model.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping to prevent overfitting.

    Tracks validation loss and stops training when no improvement
    is seen for `patience` consecutive epochs.
    """

    def __init__(self, patience: int = 5, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: float | None = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0
        return self.early_stop


class LSTMModel(nn.Module):
    """LSTM for 3-class sentiment classification.

    Architecture: Embedding -> LSTM -> Dropout -> Linear -> Softmax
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
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len)
        embedded = self.embedding(x)  # (batch, seq_len, emb_dim)
        lstm_out, (h_n, _) = self.lstm(embedded)
        # Use the last hidden state
        last_hidden = h_n[-1]  # (batch, hidden_dim)
        dropped = self.dropout(last_hidden)
        logits = self.fc(dropped)  # (batch, num_classes)
        return logits


class Trainer:
    """Generic trainer with EarlyStopping, LR scheduling, and GradientClipping."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        max_grad_norm: float = 1.0,
        patience: int = 5,
        checkpoint_dir: str = "checkpoints/lstm",
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=2
        )
        self.early_stopping = EarlyStopping(patience=patience)
        self.max_grad_norm = max_grad_norm
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
        }
        self.best_val_acc: float = 0.0
        self.best_model_path: Path | None = None

    def train_epoch(self, dataloader: DataLoader, desc: str = "Training") -> float:
        """Train one epoch, return average loss."""
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=desc, leave=False)

        for batch in pbar:
            inputs, labels = batch
            inputs = inputs.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            logits = self.model(inputs)
            loss = self.criterion(logits, labels)
            loss.backward()

            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return total_loss / len(dataloader)

    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> tuple[float, float]:
        """Validate and return (avg_loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in dataloader:
            inputs, labels = batch
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(inputs)
            loss = self.criterion(logits, labels)
            total_loss += loss.item()

            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / len(dataloader)
        acc = correct / total if total > 0 else 0.0
        return avg_loss, acc

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format seconds into h:m:s."""
        m, s = divmod(int(seconds), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h{m:02d}m{s:02d}s"
        return f"{m}m{s:02d}s"

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 50,
    ) -> dict[str, list[float]]:
        """Full training loop with early stopping and checkpointing."""
        logger.info("Starting training for %d epochs on %s", epochs, self.device)
        t_start = time.time()

        for epoch in range(1, epochs + 1):
            t_epoch_start = time.time()

            train_loss = self.train_epoch(
                train_loader, desc=f"Epoch {epoch}/{epochs}"
            )
            val_loss, val_acc = self.validate(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]["lr"]

            epoch_dur = time.time() - t_epoch_start
            elapsed = time.time() - t_start
            eta = (elapsed / epoch) * (epochs - epoch) if epoch > 0 else 0

            logger.info(
                "Epoch %3d/%d | train_loss=%.4f val_loss=%.4f val_acc=%.4f lr=%.2e | "
                "time=%s elapsed=%s ETA=%s",
                epoch, epochs, train_loss, val_loss, val_acc, current_lr,
                self._format_duration(epoch_dur),
                self._format_duration(elapsed),
                self._format_duration(eta),
            )

            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_path = self.checkpoint_dir / "best_model.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_acc": val_acc,
                        "val_loss": val_loss,
                    },
                    self.best_model_path,
                )
                logger.info("  => Saved best model (val_acc=%.4f)", val_acc)

            # Save checkpoint every 10 epochs
            if epoch % 10 == 0:
                ckpt_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                    },
                    ckpt_path,
                )

            # Early stopping
            if self.early_stopping(val_loss):
                logger.info("Early stopping triggered at epoch %d", epoch)
                break

        total_dur = time.time() - t_start
        logger.info(
            "Training complete. Best val_acc=%.4f | total time=%s",
            self.best_val_acc, self._format_duration(total_dur),
        )
        return self.history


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
    """Load preprocessed data, train LSTM, and save model."""
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "training" / "dataset" / "processed"

    # Load data
    train_ids = torch.load(processed_dir / "train_ids.pt", weights_only=False)
    val_ids = torch.load(processed_dir / "val_ids.pt", weights_only=False)
    train_labels = torch.load(processed_dir / "train_labels.pt", weights_only=False)
    val_labels = torch.load(processed_dir / "val_labels.pt", weights_only=False)
    logger.info("Train: %d, Val: %d", len(train_ids), len(val_ids))

    # DataLoaders
    batch_size = 128
    num_workers = 4
    train_loader = DataLoader(
        TensorDataset(train_ids, train_labels),
        batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_ids, val_labels), batch_size=batch_size,
        num_workers=num_workers, pin_memory=True,
    )

    # Vocab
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
        "model_type": "lstm",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMModel(
        vocab_size=vocab_size,
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
    )
    logger.info("LSTM model: %d parameters", sum(p.numel() for p in model.parameters()))

    trainer = Trainer(
        model=model,
        device=device,
        lr=2e-4,
        weight_decay=1e-5,
        max_grad_norm=1.0,
        patience=5,
        checkpoint_dir=str(project_root / "training" / "checkpoints" / "lstm"),
    )

    trainer.fit(train_loader, val_loader, epochs=50)

    # Load best checkpoint and save for deployment
    if trainer.best_model_path and trainer.best_model_path.exists():
        best_ckpt = torch.load(trainer.best_model_path, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])

    save_model(model, vocab, config, project_root / "saved_models" / "lstm")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
