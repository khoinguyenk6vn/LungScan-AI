"""Automated tests for zero data leakage and 1:1:1 balanced training sampling."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from src.data.dataset_loader import get_dataloaders
from src.data.splitting import split_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "iq_oth_patient_level"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TRAIN_CSV = PROCESSED_DIR / "train_split.csv"
TEST_CSV = PROCESSED_DIR / "test_split.csv"


@pytest.fixture(scope="module")
def split_dataframes():
    """Ensure train_split.csv and test_split.csv exist and load them."""
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        split_dataset(raw_dir=RAW_DIR, output_dir=PROCESSED_DIR, project_root=PROJECT_ROOT)
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    return train_df, test_df


def test_no_leakage_between_train_and_test(split_dataframes) -> None:
    """Verify zero image_path (and patient_id if present) overlap between Train and Test."""
    train_df, test_df = split_dataframes

    assert len(train_df) > 0, "Train split must not be empty."
    assert len(test_df) > 0, "Test split must not be empty."

    train_paths = set(train_df["image_path"].astype(str))
    test_paths = set(test_df["image_path"].astype(str))
    overlap_paths = train_paths & test_paths
    assert len(overlap_paths) == 0, f"Found {len(overlap_paths)} overlapping image paths!"

    if "patient_id" in train_df.columns and "patient_id" in test_df.columns:
        train_pids = set(train_df["patient_id"].dropna().astype(str))
        test_pids = set(test_df["patient_id"].dropna().astype(str))
        overlap_pids = train_pids & test_pids
        assert len(overlap_pids) == 0, f"Found {len(overlap_pids)} overlapping patient_ids!"

    assert set(train_df["label"].unique()) == {0, 1, 2}
    assert set(test_df["label"].unique()) == {0, 1, 2}


def test_balanced_epoch_sampling_ratio(split_dataframes) -> None:
    """Verify train_loader draws all 3 classes at roughly a 1:1:1 ratio (<=10% deviation)."""
    train_loader, test_loader = get_dataloaders(
        train_csv=TRAIN_CSV,
        test_csv=TEST_CSV,
        batch_size=16,
        num_workers=0,
        seed=42,
        project_root=PROJECT_ROOT,
    )

    first_images, first_labels = next(iter(train_loader))
    assert first_images.ndim == 4
    assert first_images.shape[1:] == (3, 224, 224)
    assert set(first_labels.tolist()).issubset({0, 1, 2})

    epoch_counts: Counter[int] = Counter()
    for _, labels in train_loader:
        epoch_counts.update(labels.tolist())

    assert set(epoch_counts.keys()) == {0, 1, 2}, f"Missing classes in epoch: {epoch_counts}"
    total_drawn = sum(epoch_counts.values())
    expected_per_class = total_drawn / 3.0

    for cls_id in (0, 1, 2):
        rel_diff = abs(epoch_counts[cls_id] - expected_per_class) / expected_per_class
        assert rel_diff <= 0.10, (
            f"Class {cls_id} count {epoch_counts[cls_id]} deviates {rel_diff:.2%} "
            f"from expected {expected_per_class:.1f} (> 10%). Counts={dict(epoch_counts)}"
        )

    assert len(test_loader.dataset) == len(split_dataframes[1])
