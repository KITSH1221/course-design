"""Compare LSTM, BiLSTM, and BERT model performance."""

import logging
import sys
from pathlib import Path
from typing import Any

# Add project root to Python path for direct script execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

LABELS_CN = ["积极 (Positive)", "中性 (Neutral)", "消极 (Negative)"]


def _evaluate_model(model, test_loader, device, model_type="lstm") -> dict[str, float]:
    """Run evaluation for a single model. Returns metrics dict."""
    from training.evaluate import evaluate_lstm_model, evaluate_bert_model

    if model_type == "bert":
        return evaluate_bert_model(model, test_loader, device)
    else:
        # Need a standard LSTM-style loader with (inputs, labels) tuples
        all_preds, all_labels = [], []

        import torch.nn as nn
        model.eval()
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                logits = model(inputs)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds.tolist())
                all_labels.extend(labels.numpy().tolist())

        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        return {
            "accuracy": accuracy_score(all_labels, all_preds),
            "precision": precision_score(all_labels, all_preds, average="weighted", zero_division=0),
            "recall": recall_score(all_labels, all_preds, average="weighted", zero_division=0),
            "f1_score": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        }


def compare_models(project_root: Path) -> pd.DataFrame:
    """Load all three models, evaluate on shared test set, return comparison."""
    processed_dir = project_root / "training" / "dataset" / "processed"
    test_ids = torch.load(processed_dir / "test_ids.pt", weights_only=False)
    test_labels = torch.load(processed_dir / "test_labels.pt", weights_only=False)
    test_bert_data = torch.load(processed_dir / "test_bert.pt", weights_only=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: dict[str, dict[str, float]] = {}

    # --- LSTM ---
    lstm_dir = project_root / "saved_models" / "lstm"
    if lstm_dir.exists():
        logger.info("Evaluating LSTM...")
        from training.train_lstm import LSTMModel
        ckpt = torch.load(lstm_dir / "model.pt", map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = LSTMModel(
            vocab_size=cfg["vocab_size"],
            embedding_dim=cfg.get("embedding_dim", 300),
            hidden_dim=cfg.get("hidden_dim", 256),
            num_layers=cfg.get("num_layers", 2),
            dropout=cfg.get("dropout", 0.5),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        loader = DataLoader(TensorDataset(test_ids, test_labels), batch_size=64)
        results["LSTM"] = _evaluate_model(model, loader, device, model_type="lstm")

    # --- BiLSTM ---
    bilstm_dir = project_root / "saved_models" / "bilstm"
    if bilstm_dir.exists():
        logger.info("Evaluating BiLSTM...")
        from training.train_bilstm import BiLSTMModel
        ckpt = torch.load(bilstm_dir / "model.pt", map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        model = BiLSTMModel(
            vocab_size=cfg["vocab_size"],
            embedding_dim=cfg.get("embedding_dim", 300),
            hidden_dim=cfg.get("hidden_dim", 256),
            num_layers=cfg.get("num_layers", 2),
            dropout=cfg.get("dropout", 0.5),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        loader = DataLoader(TensorDataset(test_ids, test_labels), batch_size=64)
        results["BiLSTM"] = _evaluate_model(model, loader, device, model_type="lstm")

    # --- BERT ---
    bert_dir = project_root / "saved_models" / "bert"
    if bert_dir.exists():
        logger.info("Evaluating BERT...")
        from transformers import AutoModelForSequenceClassification
        from training.train_bert import BERTDataset

        model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir))
        model = model.to(device)
        dataset = BERTDataset(
            test_bert_data["input_ids"],
            test_bert_data["attention_mask"],
            test_labels,
        )
        loader = DataLoader(dataset, batch_size=16)
        results["BERT"] = _evaluate_model(model, loader, device, model_type="bert")

    if not results:
        logger.warning("No models found for comparison.")
        return pd.DataFrame()

    # Build comparison table
    df = pd.DataFrame(results).T
    df.index.name = "Model"
    df = df.round(4)
    logger.info("\n%s", df.to_string())
    return df


def plot_comparison(df: pd.DataFrame, save_path: Path) -> None:
    """Bar chart comparing model metrics."""
    if df.empty:
        return

    metrics = ["accuracy", "precision", "recall", "f1_score"]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#5470c6", "#91cc75", "#ee6666"]

    for i, (model_name, row) in enumerate(df.iterrows()):
        values = [row.get(m, 0) for m in metrics]
        bars = ax.bar(x + i * width, values, width, label=model_name, color=colors[i])
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=8,
            )

    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Comparison chart saved to %s", save_path)


def main() -> None:
    """Compare all trained models."""
    project_root = Path(__file__).resolve().parent.parent
    output_dir = project_root / "training" / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = compare_models(project_root)
    if not df.empty:
        csv_path = output_dir / "model_comparison.csv"
        df.to_csv(csv_path, encoding="utf-8-sig")
        logger.info("Comparison CSV saved to %s", csv_path)

        plot_comparison(df, output_dir / "model_comparison.png")

        # Generate Markdown comparison report
        md_content = f"""# Model Comparison Report

## Performance Metrics

{df.to_markdown()}

## Comparison Chart

![Model Comparison](model_comparison.png)

## Analysis

The results show the relative performance of three approaches:

- **LSTM**: Baseline model using unidirectional LSTM
- **BiLSTM**: Improved architecture with bidirectional context
- **BERT**: Pre-trained transformer model fine-tuned for sentiment analysis

BERT is expected to outperform both LSTM variants due to its
pre-training on large-scale Chinese text.
"""
        report_path = output_dir / "comparison_report.md"
        report_path.write_text(md_content, encoding="utf-8")
        logger.info("Comparison report saved to %s", report_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    main()
