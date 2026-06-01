"""BERT fine-tuning for Chinese sentiment analysis.

Fine-tunes bert-base-chinese for 3-class sequence classification.
This is the final deployment model.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

logger = logging.getLogger(__name__)


class BERTDataset(Dataset):
    """Wraps tokenized BERT inputs for DataLoader."""

    def __init__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


class BERTTrainer:
    """Trainer for BERT fine-tuning with linear warmup scheduler."""

    def __init__(
        self,
        model: AutoModelForSequenceClassification,
        device: torch.device,
        lr: float = 2e-5,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        patience: int = 3,
        warmup_steps: int = 500,
        total_steps: int = 5000,
        checkpoint_dir: str = "checkpoints/bert",
    ) -> None:
        self.model = model.to(device)
        self.device = device

        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_params = [
            {
                "params": [p for n, p in model.named_parameters()
                          if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters()
                          if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        self.optimizer = torch.optim.AdamW(optimizer_grouped_params, lr=lr)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
        self.max_grad_norm = max_grad_norm
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.best_val_acc: float = 0.0
        self.best_model_path: Path | None = None
        self.patience = patience
        self.patience_counter = 0
        self.best_val_loss: float = float("inf")

        self.history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
        }

    def train_epoch(self, dataloader: DataLoader, desc: str = "Training") -> float:
        """Train one epoch, return average loss."""
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(dataloader, desc=desc, leave=False)

        for batch in pbar:
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()

            nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()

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
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            total_loss += outputs.loss.item()

            preds = outputs.logits.argmax(dim=1)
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
        epochs: int = 5,
    ) -> dict[str, list[float]]:
        """Fine-tune BERT with early stopping."""
        logger.info("Starting BERT fine-tuning for %d epochs on %s", epochs, self.device)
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

            epoch_dur = time.time() - t_epoch_start
            elapsed = time.time() - t_start
            eta = (elapsed / epoch) * (epochs - epoch) if epoch > 0 else 0

            logger.info(
                "Epoch %d/%d | train_loss=%.4f val_loss=%.4f val_acc=%.4f | "
                "time=%s elapsed=%s ETA=%s",
                epoch, epochs, train_loss, val_loss, val_acc,
                self._format_duration(epoch_dur),
                self._format_duration(elapsed),
                self._format_duration(eta),
            )

            # Save best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_path = self.checkpoint_dir / "best_model"
                self.model.save_pretrained(str(self.best_model_path))
                logger.info("  => Saved best model (val_acc=%.4f)", val_acc)

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    logger.info("Early stopping triggered at epoch %d", epoch)
                    break

        total_dur = time.time() - t_start
        logger.info(
            "BERT fine-tuning complete. Best val_acc=%.4f | total time=%s",
            self.best_val_acc, self._format_duration(total_dur),
        )
        return self.history


def main() -> None:
    """Load preprocessed BERT data, fine-tune, and save model."""
    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "training" / "dataset" / "processed"

    # Load BERT-tokenized data
    train_data = torch.load(processed_dir / "train_bert.pt", weights_only=False)
    val_data = torch.load(processed_dir / "val_bert.pt", weights_only=False)
    train_labels = torch.load(processed_dir / "train_labels.pt", weights_only=False)
    val_labels = torch.load(processed_dir / "val_labels.pt", weights_only=False)
    logger.info("Train: %d, Val: %d", len(train_data["input_ids"]), len(val_data["input_ids"]))

    # Datasets and DataLoaders
    batch_size = 16
    num_workers = 4
    train_dataset = BERTDataset(
        train_data["input_ids"], train_data["attention_mask"], train_labels
    )
    val_dataset = BERTDataset(
        val_data["input_ids"], val_data["attention_mask"], val_labels
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size,
        num_workers=num_workers, pin_memory=True,
    )

    # Load pre-trained BERT
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(
        "bert-base-chinese", num_labels=3
    )
    logger.info(
        "BERT model loaded: %d parameters",
        sum(p.numel() for p in model.parameters()),
    )

    # Calculate total training steps for scheduler
    total_steps = len(train_loader) * 5  # 5 epochs
    warmup_steps = int(total_steps * 0.1)

    trainer = BERTTrainer(
        model=model,
        device=device,
        lr=2e-5,
        weight_decay=0.01,
        max_grad_norm=1.0,
        patience=3,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        checkpoint_dir=str(project_root / "training" / "checkpoints" / "bert"),
    )

    trainer.fit(train_loader, val_loader, epochs=5)

    # Save final model and tokenizer for deployment
    save_dir = project_root / "saved_models" / "bert"
    if trainer.best_model_path and trainer.best_model_path.exists():
        model = AutoModelForSequenceClassification.from_pretrained(
            str(trainer.best_model_path)
        )
    model.save_pretrained(str(save_dir))
    tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
    tokenizer.save_pretrained(str(save_dir))

    # Save label map
    label_map = {0: "positive", 1: "neutral", 2: "negative"}
    with open(save_dir / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False)
    logger.info("BERT model and tokenizer saved to %s", save_dir)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
