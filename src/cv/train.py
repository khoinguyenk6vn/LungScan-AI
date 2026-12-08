"""Training script for balanced 3-class CustomCNN baseline on CPU."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

from src.cv.custom_cnn import CustomCNN
from src.data.dataset_loader import get_dataloaders, inspect_first_train_batch
from src.data.preprocessing import LABEL_TO_NAME


def set_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    train_csv: Path | str = Path("data/processed/train_split.csv"),
    test_csv: Path | str = Path("data/processed/test_split.csv"),
    checkpoint_path: Path | str = Path("models/checkpoints/balanced_baseline_cnn.pth"),
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, object]:
    """Train CustomCNN with WeightedRandomSampler and save the best checkpoint."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, _ = get_dataloaders(
        train_csv=train_csv,
        test_csv=test_csv,
        batch_size=batch_size,
        num_workers=0,
        seed=seed,
    )

    first_batch_dist = inspect_first_train_batch(train_loader)

    model = CustomCNN(num_classes=3, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    best_epoch = 0
    history: List[Dict[str, object]] = []

    print(f"Training CustomCNN on device={device} for {epochs} epochs (batch_size={batch_size}, lr={lr})")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0
        all_targets: List[int] = []
        all_preds: List[int] = []
        epoch_label_counts: Counter[int] = Counter()

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_n = labels.size(0)
            running_loss += loss.item() * batch_n
            total_samples += batch_n

            preds = torch.argmax(logits, dim=1)
            target_list = labels.cpu().tolist()
            all_targets.extend(target_list)
            all_preds.extend(preds.cpu().tolist())
            epoch_label_counts.update(target_list)

        epoch_loss = running_loss / max(1, total_samples)
        epoch_acc = sum(int(p == t) for p, t in zip(all_preds, all_targets)) / max(1, total_samples)
        epoch_bal_acc = float(balanced_accuracy_score(all_targets, all_preds))
        sampled_dist = {
            LABEL_TO_NAME[k]: epoch_label_counts.get(k, 0) for k in sorted(LABEL_TO_NAME)
        }

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {epoch_loss:.4f} | "
            f"Train Acc: {epoch_acc:.4f} | "
            f"Train BalAcc: {epoch_bal_acc:.4f} | "
            f"Sampled: {sampled_dist}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss,
                "train_acc": epoch_acc,
                "train_balanced_acc": epoch_bal_acc,
                "sampled_counts": sampled_dist,
            }
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "train_loss": epoch_loss,
                    "train_acc": epoch_acc,
                    "train_balanced_acc": epoch_bal_acc,
                    "class_names": [LABEL_TO_NAME[i] for i in sorted(LABEL_TO_NAME)],
                    "seed": seed,
                },
                ckpt_file,
            )

    print(f"Saved best checkpoint (epoch {best_epoch}, train_loss={best_loss:.4f}) to {ckpt_file}")
    return {
        "checkpoint_path": str(ckpt_file),
        "best_epoch": best_epoch,
        "best_train_loss": best_loss,
        "first_batch_distribution": first_batch_dist,
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train balanced CustomCNN baseline.")
    parser.add_argument("--train-csv", type=str, default="data/processed/train_split.csv")
    parser.add_argument("--test-csv", type=str, default="data/processed/test_split.csv")
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default="models/checkpoints/balanced_baseline_cnn.pth",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        checkpoint_path=args.checkpoint_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
