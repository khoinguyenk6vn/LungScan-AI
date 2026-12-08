"""Evaluation script for the balanced 3-class CustomCNN baseline on the held-out Test split."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.cv.custom_cnn import CustomCNN
from src.data.dataset_loader import get_dataloaders
from src.data.preprocessing import CLASS_NAMES


def save_confusion_matrix(
    cm,
    class_names: List[str],
    figure_path: Path,
) -> None:
    """Render and save a labeled confusion matrix PNG."""
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Balanced CustomCNN Baseline - Test Confusion Matrix", fontsize=12)
    plt.tight_layout()
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    train_csv: Path | str = Path("data/processed/train_split.csv"),
    test_csv: Path | str = Path("data/processed/test_split.csv"),
    checkpoint_path: Path | str = Path("models/checkpoints/balanced_baseline_cnn.pth"),
    cm_path: Path | str = Path("reports/figures/balanced_baseline_cm.png"),
    metrics_csv_path: Path | str = Path("reports/metrics/balanced_baseline_metrics.csv"),
    batch_size: int = 16,
    seed: int = 42,
) -> Dict[str, object]:
    """Evaluate checkpoint on the natural-distribution Test split and export metrics + CM."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_loader = get_dataloaders(
        train_csv=train_csv,
        test_csv=test_csv,
        batch_size=batch_size,
        num_workers=0,
        seed=seed,
    )

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    checkpoint = torch.load(ckpt_file, map_location=device, weights_only=False)
    model = CustomCNN(num_classes=len(CLASS_NAMES), dropout=0.3).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            y_true.extend(labels.tolist())
            y_pred.extend(preds.cpu().tolist())

    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    labels_order = list(range(len(CLASS_NAMES)))
    class_names_list = list(CLASS_NAMES)
    report_str = classification_report(
        y_true,
        y_pred,
        labels=labels_order,
        target_names=class_names_list,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_order,
        target_names=class_names_list,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    cm_file = Path(cm_path)
    save_confusion_matrix(cm, class_names_list, cm_file)

    rows = [
        {
            "scope": "overall",
            "class_name": "ALL",
            "accuracy": round(accuracy, 6),
            "balanced_accuracy": round(balanced_acc, 6),
            "precision": round(float(macro_p), 6),
            "recall": round(float(macro_r), 6),
            "f1_score": round(float(macro_f1), 6),
            "support": len(y_true),
        }
    ]
    for cls_name in class_names_list:
        cls_stats = report_dict[cls_name]
        rows.append(
            {
                "scope": "per_class",
                "class_name": cls_name,
                "accuracy": None,
                "balanced_accuracy": None,
                "precision": round(float(cls_stats["precision"]), 6),
                "recall": round(float(cls_stats["recall"]), 6),
                "f1_score": round(float(cls_stats["f1-score"]), 6),
                "support": int(cls_stats["support"]),
            }
        )

    metrics_file = Path(metrics_csv_path)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(metrics_file, index=False)

    print("\n=== TEST EVALUATION REPORT (NATURAL DISTRIBUTION) ===")
    print(f"Test Samples      : {len(y_true)}")
    print(f"Accuracy          : {accuracy:.4f}")
    print(f"Balanced Accuracy : {balanced_acc:.4f}")
    print(f"Macro Precision   : {float(macro_p):.4f}")
    print(f"Macro Recall      : {float(macro_r):.4f}")
    print(f"Macro F1          : {float(macro_f1):.4f}")
    print("\nDetailed Classification Report:")
    print(report_str)
    print("Confusion Matrix (rows=True, cols=Pred):")
    print(cm)
    print(f"\nSaved Confusion Matrix : {cm_file}")
    print(f"Saved Metrics CSV      : {metrics_file}")
    print("=====================================================\n")

    return {
        "num_test_samples": len(y_true),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": {c: report_dict[c] for c in class_names_list},
        "confusion_matrix": cm.tolist(),
        "cm_path": str(cm_file),
        "metrics_csv_path": str(metrics_file),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate balanced CustomCNN on Test split.")
    parser.add_argument("--train-csv", type=str, default="data/processed/train_split.csv")
    parser.add_argument("--test-csv", type=str, default="data/processed/test_split.csv")
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="models/checkpoints/balanced_baseline_cnn.pth",
    )
    parser.add_argument(
        "--cm-path",
        type=str,
        default="reports/figures/balanced_baseline_cm.png",
    )
    parser.add_argument(
        "--metrics-csv-path",
        type=str,
        default="reports/metrics/balanced_baseline_metrics.csv",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_model(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        checkpoint_path=args.checkpoint_path,
        cm_path=args.cm_path,
        metrics_csv_path=args.metrics_csv_path,
        batch_size=args.batch_size,
        seed=args.seed,
    )
