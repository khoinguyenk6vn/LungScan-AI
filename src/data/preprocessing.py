"""CT image preprocessing and augmentation transforms."""

from __future__ import annotations

from typing import Tuple

from torchvision import transforms

IMAGE_SIZE: Tuple[int, int] = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ("Normal", "Benign", "Malignant")
LABEL_TO_NAME = {0: "Normal", 1: "Benign", 2: "Malignant"}


def get_train_transforms(image_size: Tuple[int, int] = IMAGE_SIZE) -> transforms.Compose:
    """Return training transforms with augmentation to prevent overfitting on oversampled classes."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: Tuple[int, int] = IMAGE_SIZE) -> transforms.Compose:
    """Return deterministic evaluation/test transforms without augmentation."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
