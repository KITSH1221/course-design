"""Model evaluation: metrics, confusion matrix, and training curves."""

import json
import logging
import sys
from pathlib import Path
from typing import Any

# Add project root to Python path for direct script execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset, TensorDataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

LABELS_CN = ["积极 (Positive)", "中性 (Neutral)", "消极 (Negative)"]


class BERTTestDataset(Dataset):
    """Wrapper for BERT test data."""

    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }


def evaluate_lstm_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate LSTM/BiLSTM model on test set."""
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    return _compute_metrics(all_labels, all_preds)


def evaluate_bert_model(
    model: AutoModelForSequenceClassification,
    test_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate BERT model on test set."""
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = outputs.logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    return _compute_metrics(all_labels, all_preds)


def _compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute all evaluation metrics."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    logger.info("Accuracy:  %.4f", acc)
    logger.info("Precision: %.4f", prec)
    logger.info("Recall:    %.4f", rec)
    logger.info("F1 Score:  %.4f", f1)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm.tolist(),
        "predictions": y_pred,
        "labels": y_true,
        "classification_report": classification_report(
            y_true, y_pred, target_names=LABELS_CN, zero_division=0
        ),
    }


def plot_confusion_matrix(cm: np.ndarray, save_path: str | Path) -> None:
    """Generate and save confusion matrix plot."""
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=LABELS_CN,
        yticklabels=LABELS_CN,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrix saved to %s", save_path)


def plot_training_curves(history: dict, save_dir: str | Path) -> None:
    """Plot train/val loss and accuracy curves."""
    save_dir = Path(save_dir)
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curve
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(epochs, history["train_loss"], "b-", label="Train Loss")
    ax.plot(epochs, history["val_loss"], "r-", label="Val Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Accuracy curve
    if "val_acc" in history:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(epochs, history["val_acc"], "g-", label="Val Accuracy")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Validation Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(save_dir / "accuracy_curve.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    logger.info("Training curves saved to %s", save_dir)


def generate_report(metrics: dict, output_path: str | Path) -> None:
    """Write evaluation report as Markdown."""
    output_path = Path(output_path)
    content = f"""# Model Evaluation Report

## Metrics

| Metric    | Value    |
|-----------|----------|
| Accuracy  | {metrics['accuracy']:.4f} |
| Precision | {metrics['precision']:.4f} |
| Recall    | {metrics['recall']:.4f} |
| F1 Score  | {metrics['f1_score']:.4f} |

## Classification Report

```
{metrics['classification_report']}
```

## Confusion Matrix

![Confusion Matrix](confusion_matrix.png)

## Training Curves

### Loss Curve
![Loss Curve](loss_curve.png)

### Accuracy Curve
![Accuracy Curve](accuracy_curve.png)
"""
    output_path.write_text(content, encoding="utf-8")
    logger.info("Report saved to %s", output_path)


def evaluate_lstm_bilstm(
    model_path: str,
    test_ids_path: str,
    test_labels_path: str,
    output_dir: str,
    model_type: str = "lstm",
) -> dict[str, Any]:
    """Load LSTM/BiLSTM model and evaluate."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model checkpoint
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model_state = checkpoint["model_state_dict"]

    # Load test data
    test_ids = torch.load(test_ids_path, weights_only=False)
    test_labels = torch.load(test_labels_path, weights_only=False)

    # Import model class
    if model_type == "bilstm":
        from training.train_bilstm import BiLSTMModel as ModelClass
    else:
        from training.train_lstm import LSTMModel as ModelClass

    model = ModelClass(
        vocab_size=config["vocab_size"],
        embedding_dim=config.get("embedding_dim", 300),
        hidden_dim=config.get("hidden_dim", 256),
        num_layers=config.get("num_layers", 2),
        num_classes=config.get("num_classes", 3),
        dropout=config.get("dropout", 0.5),
    )
    model.load_state_dict(model_state)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    test_loader = DataLoader(
        TensorDataset(test_ids, test_labels), batch_size=64
    )

    logger.info("Evaluating %s model...", model_type.upper())
    metrics = evaluate_lstm_model(model, test_loader, device)

    # Plots
    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(cm, output_dir / f"{model_type}_confusion_matrix.png")

    return metrics


def evaluate_bert(
    model_dir: str,
    test_data_path: str,
    test_labels_path: str,
    output_dir: str,
) -> dict[str, Any]:
    """Load BERT model and evaluate."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = model.to(device)

    test_data = torch.load(test_data_path, weights_only=False)
    test_labels = torch.load(test_labels_path, weights_only=False)

    test_dataset = BERTTestDataset(test_data["input_ids"], test_data["attention_mask"])
    test_loader = DataLoader(test_dataset, batch_size=16)

    # We need labels in the loader for evaluate_bert_model
    # So rebuild loader with labels
    from training.train_bert import BERTDataset

    test_dataset_with_labels = BERTDataset(
        test_data["input_ids"], test_data["attention_mask"], test_labels
    )
    test_loader = DataLoader(test_dataset_with_labels, batch_size=16)

    logger.info("Evaluating BERT model...")
    metrics = evaluate_bert_model(model, test_loader, device)

    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(cm, output_dir / "bert_confusion_matrix.png")

    return metrics


def main() -> None:
    """Evaluate specified model on test set."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a sentiment model")
    parser.add_argument(
        "--model_type",
        choices=["lstm", "bilstm", "bert"],
        default="lstm",
        help="Model type to evaluate",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "training" / "dataset" / "processed"
    output_dir = project_root / "training" / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.model_type in ("lstm", "bilstm"):
        model_path = project_root / "saved_models" / args.model_type / "model.pt"
        metrics = evaluate_lstm_bilstm(
            str(model_path),
            str(processed_dir / "test_ids.pt"),
            str(processed_dir / "test_labels.pt"),
            str(output_dir),
            model_type=args.model_type,
        )
    else:
        metrics = evaluate_bert(
            str(project_root / "saved_models" / "bert"),
            str(processed_dir / "test_bert.pt"),
            str(processed_dir / "test_labels.pt"),
            str(output_dir),
        )

    generate_report(metrics, output_dir / f"{args.model_type}_evaluation_report.md")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
