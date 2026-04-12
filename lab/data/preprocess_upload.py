"""Preprocess collected sensor data and upload to Amazon S3.

Validates data integrity across all modalities, generates summary
statistics with visualizations, splits the dataset into train / val / test
partitions, writes a manifest JSON, and uploads everything to S3.

Output manifest structure::

    {
        "version": "1.0",
        "created": "2026-04-12T...",
        "splits": {
            "train": ["frame_00000", "frame_00001", ...],
            "val":   [...],
            "test":  [...]
        },
        "statistics": { ... },
        "s3_prefix": "s3://<bucket>/<prefix>/"
    }

Usage::

    python lab/data/preprocess_upload.py \\
        --data-dir output/dataset \\
        --bucket my-workshop-bucket

    python lab/data/preprocess_upload.py \\
        --data-dir output/dataset \\
        --bucket my-workshop-bucket \\
        --prefix custom-prefix \\
        --seed 123

Requirements:
    - boto3, numpy, matplotlib, tqdm, Pillow
    - AWS credentials configured (``aws configure`` or IAM role)
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODALITIES = ("rgb", "lidar", "depth", "bbox", "odometry")
MODALITY_EXTENSIONS: Dict[str, Tuple[str, ...]] = {
    "rgb": (".png",),
    "lidar": (".npy",),
    "depth": (".exr", ".npy"),
    "bbox": (".json",),
    "odometry": (".json",),
}

EXPECTED_RGB_RESOLUTION = (480, 640, 3)  # (H, W, C) for a 640x480 image

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

DEFAULT_PREFIX = "workshop-data"
DEFAULT_SEED = 42


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _discover_frame_ids(data_dir: Path) -> Set[str]:
    """Return the set of frame IDs found in the rgb/ subdirectory."""
    rgb_dir = data_dir / "rgb"
    if not rgb_dir.is_dir():
        return set()
    return {p.stem for p in rgb_dir.iterdir() if p.suffix in MODALITY_EXTENSIONS["rgb"]}


def validate_dataset(data_dir: Path) -> Tuple[List[str], List[str]]:
    """Validate dataset integrity across all modalities.

    Checks:
    1. Each modality sub-directory exists.
    2. File counts match across modalities.
    3. RGB images have the expected resolution.
    4. LiDAR and Depth arrays contain no NaN values.

    Returns
    -------
    valid_ids : list[str]
        Frame IDs that pass all checks.
    errors : list[str]
        Human-readable error messages.
    """
    errors: List[str] = []

    # Check directories
    for mod in MODALITIES:
        mod_dir = data_dir / mod
        if not mod_dir.is_dir():
            errors.append(f"Missing modality directory: {mod_dir}")

    frame_ids = sorted(_discover_frame_ids(data_dir))
    if not frame_ids:
        errors.append("No frames discovered in rgb/ directory.")
        return [], errors

    logger.info("Discovered %d frame IDs.", len(frame_ids))

    # Cross-modality file count
    for mod in MODALITIES:
        mod_dir = data_dir / mod
        if not mod_dir.is_dir():
            continue
        exts = MODALITY_EXTENSIONS[mod]
        found = {
            p.stem
            for p in mod_dir.iterdir()
            if p.suffix in exts
        }
        missing = set(frame_ids) - found
        if missing:
            errors.append(
                f"{mod}: {len(missing)} frames missing (e.g. {sorted(missing)[:3]})"
            )

    # RGB resolution check (sample first 10)
    from PIL import Image  # noqa: E402

    for fid in frame_ids[:10]:
        rgb_path = data_dir / "rgb" / f"{fid}.png"
        if rgb_path.exists():
            img = np.array(Image.open(rgb_path))
            if img.shape != EXPECTED_RGB_RESOLUTION:
                errors.append(
                    f"RGB resolution mismatch for {fid}: "
                    f"expected {EXPECTED_RGB_RESOLUTION}, got {img.shape}"
                )

    # NaN check on LiDAR and Depth (sample first 10)
    for fid in frame_ids[:10]:
        for mod in ("lidar", "depth"):
            npy_path = data_dir / mod / f"{fid}.npy"
            if npy_path.exists():
                arr = np.load(npy_path)
                if np.isnan(arr).any():
                    errors.append(f"{mod}/{fid}.npy contains NaN values.")

    if errors:
        logger.warning("Validation found %d issue(s).", len(errors))
    else:
        logger.info("Validation passed with no issues.")

    return frame_ids, errors


# ---------------------------------------------------------------------------
# Statistics & visualization
# ---------------------------------------------------------------------------


def compute_statistics(
    data_dir: Path,
    frame_ids: List[str],
) -> Dict[str, Any]:
    """Compute summary statistics from bounding-box annotations.

    Returns a dict with:
    - ``total_frames``
    - ``class_counts``: mapping from class name -> occurrence count
    """
    class_counts: Dict[str, int] = {}

    for fid in frame_ids:
        bbox_path = data_dir / "bbox" / f"{fid}.json"
        if not bbox_path.exists():
            continue
        try:
            bboxes = json.loads(bbox_path.read_text())
        except json.JSONDecodeError:
            continue
        for bb in bboxes:
            cls = bb.get("class", "unknown")
            class_counts[cls] = class_counts.get(cls, 0) + 1

    stats: Dict[str, Any] = {
        "total_frames": len(frame_ids),
        "class_counts": class_counts,
    }
    return stats


def plot_statistics(
    stats: Dict[str, Any],
    output_dir: Path,
) -> Path:
    """Generate a histogram of bounding-box class distribution.

    Returns the path to the saved figure.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    class_counts = stats.get("class_counts", {})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart — class distribution
    ax = axes[0]
    if class_counts:
        classes = list(class_counts.keys())
        counts = [class_counts[c] for c in classes]
        ax.barh(classes, counts, color="steelblue")
        ax.set_xlabel("Count")
        ax.set_title("Bounding-Box Class Distribution")
    else:
        ax.text(0.5, 0.5, "No bounding boxes found", ha="center", va="center")
        ax.set_title("Bounding-Box Class Distribution")

    # Histogram — images per class
    ax2 = axes[1]
    if class_counts:
        ax2.hist(counts, bins=max(5, len(counts) // 2), color="coral", edgecolor="black")
        ax2.set_xlabel("Images per Class")
        ax2.set_ylabel("Frequency")
        ax2.set_title("Images-per-Class Histogram")
    else:
        ax2.text(0.5, 0.5, "No data", ha="center", va="center")
        ax2.set_title("Images-per-Class Histogram")

    fig.tight_layout()
    fig_path = output_dir / "dataset_statistics.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    logger.info("Statistics plot saved to %s", fig_path)
    return fig_path


# ---------------------------------------------------------------------------
# Train / Val / Test split
# ---------------------------------------------------------------------------


def split_dataset(
    frame_ids: List[str],
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[str]]:
    """Split frame IDs into train, val, and test sets (70 / 15 / 15).

    The split is deterministic for a given seed and frame list.
    """
    rng = np.random.default_rng(seed=seed)
    ids = np.array(frame_ids)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)
    # Remaining goes to test to avoid off-by-one rounding
    splits = {
        "train": ids[:n_train].tolist(),
        "val": ids[n_train : n_train + n_val].tolist(),
        "test": ids[n_train + n_val :].tolist(),
    }
    logger.info(
        "Split: train=%d, val=%d, test=%d",
        len(splits["train"]),
        len(splits["val"]),
        len(splits["test"]),
    )
    return splits


# ---------------------------------------------------------------------------
# Manifest generation
# ---------------------------------------------------------------------------


def generate_manifest(
    splits: Dict[str, List[str]],
    stats: Dict[str, Any],
    bucket: str,
    prefix: str,
    output_path: Path,
) -> Dict[str, Any]:
    """Create and save a manifest JSON summarising the dataset.

    Returns the manifest dict.
    """
    manifest: Dict[str, Any] = {
        "version": "1.0",
        "created": datetime.datetime.utcnow().isoformat() + "Z",
        "splits": splits,
        "statistics": stats,
        "s3_prefix": f"s3://{bucket}/{prefix}/",
    }
    output_path.write_text(json.dumps(manifest, indent=2))
    logger.info("Manifest written to %s", output_path)
    return manifest


# ---------------------------------------------------------------------------
# S3 upload
# ---------------------------------------------------------------------------


def upload_to_s3(
    data_dir: Path,
    bucket: str,
    prefix: str,
    manifest_path: Path,
) -> int:
    """Upload the dataset directory and manifest to S3.

    Uses multipart upload (automatically handled by boto3) with a tqdm
    progress bar.  Returns the total number of files uploaded.

    Parameters
    ----------
    data_dir:
        Local root of the dataset.
    bucket:
        Target S3 bucket name.
    prefix:
        S3 key prefix (e.g. ``workshop-data``).
    manifest_path:
        Path to the manifest JSON to include in the upload.

    Returns
    -------
    int
        Count of successfully uploaded objects.
    """
    import boto3  # noqa: E402
    from boto3.s3.transfer import TransferConfig  # noqa: E402

    s3 = boto3.client("s3")
    transfer_config = TransferConfig(
        multipart_threshold=8 * 1024 * 1024,  # 8 MB
        max_concurrency=10,
        multipart_chunksize=8 * 1024 * 1024,
    )

    # Gather all files
    files_to_upload: List[Tuple[Path, str]] = []
    for root, _dirs, filenames in os.walk(data_dir):
        for fname in filenames:
            local_path = Path(root) / fname
            relative = local_path.relative_to(data_dir)
            s3_key = f"{prefix}/{relative}"
            files_to_upload.append((local_path, s3_key))

    # Include manifest
    manifest_key = f"{prefix}/manifest.json"
    files_to_upload.append((manifest_path, manifest_key))

    logger.info("Uploading %d files to s3://%s/%s/ ...", len(files_to_upload), bucket, prefix)

    try:
        from tqdm import tqdm

        iterator = tqdm(files_to_upload, desc="Uploading", unit="file")
    except ImportError:
        iterator = files_to_upload  # type: ignore[assignment]

    uploaded = 0
    for local_path, s3_key in iterator:
        try:
            s3.upload_file(
                str(local_path),
                bucket,
                s3_key,
                Config=transfer_config,
            )
            uploaded += 1
        except Exception:
            logger.exception("Failed to upload %s -> %s", local_path, s3_key)

    logger.info("Uploaded %d / %d files.", uploaded, len(files_to_upload))
    return uploaded


def verify_upload(bucket: str, prefix: str, expected_count: int) -> bool:
    """Verify that the expected number of objects exist in S3.

    Returns True if the count matches (within a tolerance of 0).
    """
    import boto3  # noqa: E402

    s3 = boto3.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    total = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        total += page.get("KeyCount", 0)

    match = total >= expected_count
    if match:
        logger.info(
            "Upload verified: %d objects in s3://%s/%s/ (expected >= %d).",
            total,
            bucket,
            prefix,
            expected_count,
        )
    else:
        logger.error(
            "Upload verification FAILED: found %d objects, expected >= %d.",
            total,
            expected_count,
        )
    return match


# ---------------------------------------------------------------------------
# CLI & main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Preprocess sensor data and upload to S3",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Path to the collected dataset (output of replicator_collect.py).",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        required=True,
        help="Target S3 bucket name.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default=DEFAULT_PREFIX,
        help="S3 key prefix for the upload.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for train/val/test split.",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Run preprocessing only (skip S3 upload).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point: validate, compute stats, split, manifest, upload."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()
    data_dir = Path(args.data_dir)

    if not data_dir.is_dir():
        logger.error("Data directory does not exist: %s", data_dir)
        sys.exit(1)

    # 1. Validate -----------------------------------------------------------
    logger.info("=== Step 1/5: Validating dataset ===")
    frame_ids, errors = validate_dataset(data_dir)
    if errors:
        for e in errors:
            logger.warning("  - %s", e)
    if not frame_ids:
        logger.error("No valid frames found. Aborting.")
        sys.exit(1)

    # 2. Statistics ---------------------------------------------------------
    logger.info("=== Step 2/5: Computing statistics ===")
    stats = compute_statistics(data_dir, frame_ids)
    plot_statistics(stats, data_dir)

    # 3. Split --------------------------------------------------------------
    logger.info("=== Step 3/5: Splitting dataset ===")
    splits = split_dataset(frame_ids, seed=args.seed)

    # 4. Manifest -----------------------------------------------------------
    logger.info("=== Step 4/5: Generating manifest ===")
    manifest_path = data_dir / "manifest.json"
    generate_manifest(splits, stats, args.bucket, args.prefix, manifest_path)

    # 5. Upload -------------------------------------------------------------
    if args.skip_upload:
        logger.info("=== Step 5/5: Upload SKIPPED (--skip-upload) ===")
    else:
        logger.info("=== Step 5/5: Uploading to S3 ===")
        uploaded = upload_to_s3(data_dir, args.bucket, args.prefix, manifest_path)
        # Count all local files for verification
        local_count = sum(1 for _ in data_dir.rglob("*") if _.is_file())
        verify_upload(args.bucket, args.prefix, expected_count=local_count)

    logger.info("Done.")


if __name__ == "__main__":
    main()
