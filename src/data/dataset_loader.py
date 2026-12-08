"""PyTorch Dataset and balanced DataLoader builders for LungScan-AI."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.data.preprocessing import LABEL_TO_NAME, get_eval_transforms, get_train_transforms


class LungCTDataset(Dataset):
    """Dataset reading CT slice paths and integer labels from a split CSV or DataFrame."""

    def __init__(
        self,
        data_source: Path | str | pd.DataFrame,
        transform=None,
        project_root: Optional[Path] = None,
    ) -> None:
        if isinstance(data_source, pd.DataFrame):
            self.df = data_source.reset_index(drop=True)
        else:
            self.df = pd.read_csv(data_source)

        self.transform = transform
        self.root = Path(project_root) if project_root is not None else Path.cwd()
        self.image_paths = self.df["image_path"].tolist()
        self.labels = [int(x) for x in self.df["label"].tolist()]

    def __len__(self) -> int:
        return len(self.labels)

    def _resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        return path if path.is_absolute() else (self.root / path)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self._resolve_path(self.image_paths[idx])
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
        if self.transform is not None:
            tensor_img = self.transform(rgb_img)
        else:
            tensor_img = get_eval_transforms()(rgb_img)
        return tensor_img, self.labels[idx]


def build_weighted_sampler(
    labels: Sequence[int],
    seed: int = 42,
) -> Tuple[WeightedRandomSampler, Dict[int, int], int]:
    """Build inverse-frequency WeightedRandomSampler yielding 1:1:1 class sampling per epoch."""
    class_counts = Counter(int(lbl) for lbl in labels)
    if not class_counts:
        raise ValueError("Cannot build WeightedRandomSampler from empty labels.")

    class_weights = {cls_id: 1.0 / count for cls_id, count in class_counts.items()}
    sample_weights = torch.tensor(
        [class_weights[int(lbl)] for lbl in labels],
        dtype=torch.double,
    )
    max_train_class_count = max(class_counts.values())
    num_classes = len(class_counts)
    num_samples = num_classes * max_train_class_count

    generator = torch.Generator()
    generator.manual_seed(seed)

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=num_samples,
        replacement=True,
        generator=generator,
    )
    return sampler, dict(class_counts), num_samples


def get_dataloaders(
    train_csv: Path | str = Path("data/processed/train_split.csv"),
    test_csv: Path | str = Path("data/processed/test_split.csv"),
    batch_size: int = 16,
    num_workers: int = 0,
    seed: int = 42,
    project_root: Optional[Path] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Create balanced train_loader (WeightedRandomSampler) and natural test_loader."""
    train_dataset = LungCTDataset(
        data_source=train_csv,
        transform=get_train_transforms(),
        project_root=project_root,
    )
    test_dataset = LungCTDataset(
        data_source=test_csv,
        transform=get_eval_transforms(),
        project_root=project_root,
    )

    sampler, _, _ = build_weighted_sampler(train_dataset.labels, seed=seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, test_loader


def inspect_first_train_batch(train_loader: DataLoader) -> Dict[str, int]:
    """Fetch the first batch from train_loader and verify shape and class distribution."""
    images, labels = next(iter(train_loader))
    counts = Counter(int(lbl) for lbl in labels.tolist())
    named_counts = {LABEL_TO_NAME.get(k, str(k)): counts.get(k, 0) for k in sorted(LABEL_TO_NAME)}
    print(
        f"[Batch Check] First train batch shape: {tuple(images.shape)}, "
        f"dtype: {images.dtype}, class distribution: {named_counts}"
    )
    return named_counts
