"""Dataset inspection and leakage-aware 80/20 splitting for IQ-OTH/NCCD."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_NAME_TO_LABEL: Dict[str, int] = {
    "Normal": 0,
    "Benign": 1,
    "Malignant": 2,
}
LABEL_TO_CLASS_NAME: Dict[int, str] = {v: k for k, v in CLASS_NAME_TO_LABEL.items()}
METADATA_FILENAMES = ("Dataset_Metadata.csv", "Patient_Summary.csv")


def map_folder_to_class(folder_name: str) -> Tuple[str, int]:
    """Map raw dataset class folder names flexibly to canonical class name and label."""
    normalized = folder_name.strip().lower()
    if "normal" in normalized:
        return "Normal", 0
    if any(token in normalized for token in ("begin", "bengin", "benign")):
        return "Benign", 1
    if "malignant" in normalized:
        return "Malignant", 2
    raise ValueError(f"Unrecognized class folder name: {folder_name!r}")


def _find_metadata_csv(raw_dir: Path) -> Optional[Path]:
    """Check if known metadata CSV files exist inside raw_dir or its parent."""
    candidates = [raw_dir, raw_dir.parent]
    target_names = {name.lower() for name in METADATA_FILENAMES}
    for base in candidates:
        if not base.exists():
            continue
        for item in base.iterdir():
            if item.is_file() and item.name.lower() in target_names:
                return item
    return None


def _load_patient_lookup(metadata_csv: Path) -> Dict[str, str]:
    """Extract filename/path -> patient_id mapping from a metadata CSV if present."""
    df = pd.read_csv(metadata_csv)
    cols_lower = {c.lower().strip(): c for c in df.columns}
    patient_col = None
    for candidate in ("patient_id", "patientid", "case_id", "caseid", "id"):
        if candidate in cols_lower:
            patient_col = cols_lower[candidate]
            break
    if patient_col is None:
        return {}

    path_col = None
    for candidate in ("image_path", "filepath", "file_path", "filename", "image_name", "file_name"):
        if candidate in cols_lower:
            path_col = cols_lower[candidate]
            break
    if path_col is None:
        return {}

    lookup: Dict[str, str] = {}
    for _, row in df.iterrows():
        pid = row[patient_col]
        key = row[path_col]
        if pd.notna(pid) and pd.notna(key):
            lookup[Path(str(key)).name.lower()] = str(pid).strip()
    return lookup


def scan_dataset(raw_dir: Path, project_root: Optional[Path] = None) -> Tuple[pd.DataFrame, bool]:
    """Scan raw_dir for valid images and detect whether real patient_id exists."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    root = project_root or Path.cwd()
    metadata_csv = _find_metadata_csv(raw_dir)
    patient_lookup = _load_patient_lookup(metadata_csv) if metadata_csv else {}

    records: List[Dict[str, object]] = []
    has_subdir_patients = False

    class_dirs = sorted([d for d in raw_dir.iterdir() if d.is_dir()], key=lambda p: p.name.lower())
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {raw_dir}")

    for class_dir in class_dirs:
        label_name, label_id = map_folder_to_class(class_dir.name)
        subdirs = [p for p in class_dir.iterdir() if p.is_dir()]
        if subdirs:
            has_subdir_patients = True

        for file_path in sorted(class_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in VALID_EXTENSIONS:
                continue

            rel_parent = file_path.parent.relative_to(class_dir)
            patient_id: Optional[str] = None
            if rel_parent != Path("."):
                # Subdirectory name represents patient_id when nested under class directory.
                patient_id = f"{label_name}_{rel_parent.parts[0]}"
            elif file_path.name.lower() in patient_lookup:
                patient_id = patient_lookup[file_path.name.lower()]

            try:
                stored_path = file_path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                stored_path = file_path.as_posix()

            record: Dict[str, object] = {
                "image_path": stored_path,
                "filename": file_path.name,
                "source_folder": class_dir.name,
                "label_name": label_name,
                "label": label_id,
            }
            if patient_id is not None:
                record["patient_id"] = patient_id
            records.append(record)

    if not records:
        raise ValueError(f"No valid image files found under {raw_dir}")

    df = pd.DataFrame(records)
    has_patient_id = (
        "patient_id" in df.columns
        and df["patient_id"].notna().all()
        and (has_subdir_patients or bool(patient_lookup))
    )
    if not has_patient_id and "patient_id" in df.columns:
        df = df.drop(columns=["patient_id"])

    return df, has_patient_id


def split_dataset(
    raw_dir: Path | str = Path("data/raw/iq_oth_patient_level"),
    output_dir: Path | str = Path("data/processed"),
    test_size: float = 0.2,
    random_state: int = 42,
    project_root: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset 80/20 (patient-level if patient_id exists, else stratified image-level)."""
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df, has_patient_id = scan_dataset(raw_path, project_root=project_root)

    if has_patient_id:
        logger.info("Found patient_id metadata. Performing StratifiedGroupKFold 80/20 split.")
        n_splits = max(2, round(1.0 / test_size))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        train_idx, test_idx = next(sgkf.split(df, df["label"], groups=df["patient_id"]))
        train_df = df.iloc[train_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)
    else:
        warning_msg = "[WARNING] Khong tim thay patient_id, su dung Stratified Image-Level Split 80/20"
        logger.warning(warning_msg)
        print(warning_msg)
        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df["label"],
            random_state=random_state,
        )
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

    train_csv = out_path / "train_split.csv"
    test_csv = out_path / "test_split.csv"
    train_df.to_csv(train_csv, index=False)
    test_df.to_csv(test_csv, index=False)

    print_split_summary(train_df, test_df)
    logger.info("Saved splits to %s and %s", train_csv, test_csv)
    return train_df, test_df


def print_split_summary(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Print class counts in Train, expected WeightedRandomSampler epoch counts, and Test."""
    train_counts = train_df["label"].value_counts().to_dict()
    test_counts = test_df["label"].value_counts().to_dict()
    max_train_count = max(train_counts.get(lbl, 0) for lbl in LABEL_TO_CLASS_NAME)
    total_epoch_samples = 3 * max_train_count

    print("\n=== DATA SPLIT & BALANCED SAMPLER SUMMARY ===")
    header = f"{'Class':<12} | {'Label':<5} | {'Train (Raw)':<12} | {'Sampler / Epoch (1:1:1)':<24} | {'Test (Raw)':<10} | {'Total':<6}"
    print(header)
    print("-" * len(header))
    for label_id in sorted(LABEL_TO_CLASS_NAME):
        name = LABEL_TO_CLASS_NAME[label_id]
        tr_cnt = train_counts.get(label_id, 0)
        te_cnt = test_counts.get(label_id, 0)
        print(
            f"{name:<12} | {label_id:<5} | {tr_cnt:<12} | {max_train_count:<24} | {te_cnt:<10} | {tr_cnt + te_cnt:<6}"
        )
    print("-" * len(header))
    print(
        f"{'TOTAL':<12} | {'-':<5} | {len(train_df):<12} | {total_epoch_samples:<24} | {len(test_df):<10} | {len(train_df) + len(test_df):<6}"
    )
    print("=============================================\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split IQ-OTH/NCCD dataset into Train/Test CSVs.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/iq_oth_patient_level")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.seed,
    )
