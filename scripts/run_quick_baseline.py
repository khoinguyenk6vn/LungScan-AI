"""End-to-end quick baseline runner: Split -> Pytest -> Train -> Evaluate -> Summary."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cv.evaluate import evaluate_model
from src.cv.train import train_model
from src.data.splitting import split_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run balanced 3-class CustomCNN baseline pipeline.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/iq_oth_patient_level")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    processed_dir = PROJECT_ROOT / args.processed_dir
    train_csv = processed_dir / "train_split.csv"
    test_csv = processed_dir / "test_split.csv"
    ckpt_path = PROJECT_ROOT / "models" / "checkpoints" / "balanced_baseline_cnn.pth"
    cm_path = PROJECT_ROOT / "reports" / "figures" / "balanced_baseline_cm.png"
    metrics_csv_path = PROJECT_ROOT / "reports" / "metrics" / "balanced_baseline_metrics.csv"

    print("[1/4] Running dataset scan & 80/20 split...")
    train_df, test_df = split_dataset(
        raw_dir=PROJECT_ROOT / args.raw_dir,
        output_dir=processed_dir,
        test_size=0.2,
        random_state=args.seed,
        project_root=PROJECT_ROOT,
    )

    print("[2/4] Running pytest data pipeline checks...")
    pytest_cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(PROJECT_ROOT / "tests" / "test_data_pipeline.py"),
        "-v",
    ]
    subprocess.run(pytest_cmd, check=True, cwd=str(PROJECT_ROOT))

    print("[3/4] Training balanced CustomCNN baseline...")
    train_summary = train_model(
        train_csv=train_csv,
        test_csv=test_csv,
        checkpoint_path=ckpt_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )

    print("[4/4] Evaluating on held-out Test split...")
    eval_summary = evaluate_model(
        train_csv=train_csv,
        test_csv=test_csv,
        checkpoint_path=ckpt_path,
        cm_path=cm_path,
        metrics_csv_path=metrics_csv_path,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    print("================ PIPELINE SUMMARY REPORT ================")
    print(f"Train samples (raw)       : {len(train_df)}")
    print(f"Test samples (natural)    : {len(test_df)}")
    print(f"First batch class counts  : {train_summary['first_batch_distribution']}")
    print(f"Best checkpoint epoch     : {train_summary['best_epoch']} (train_loss={train_summary['best_train_loss']:.4f})")
    print(f"Test Accuracy             : {eval_summary['accuracy']:.4f}")
    print(f"Test Balanced Accuracy    : {eval_summary['balanced_accuracy']:.4f}")
    print(f"Test Macro Precision      : {eval_summary['macro_precision']:.4f}")
    print(f"Test Macro Recall         : {eval_summary['macro_recall']:.4f}")
    print(f"Test Macro F1             : {eval_summary['macro_f1']:.4f}")
    for cls_name, stats in eval_summary["per_class"].items():
        print(
            f"  - {cls_name:<9} | Precision={stats['precision']:.4f} | "
            f"Recall={stats['recall']:.4f} | F1={stats['f1-score']:.4f} | Support={int(stats['support'])}"
        )
    print(f"Checkpoint                : {ckpt_path}")
    print(f"Confusion Matrix          : {cm_path}")
    print(f"Metrics CSV               : {metrics_csv_path}")
    print("=========================================================")


if __name__ == "__main__":
    main()
