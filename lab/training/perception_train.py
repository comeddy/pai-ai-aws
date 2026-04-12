"""Perception model fine-tuning script for SageMaker Training.

Fine-tunes a pre-trained object detection model (DetectNet-style) on
warehouse obstacle data. Designed to run inside a SageMaker Training Job
with TAO Toolkit container.

Environment Variables (set by SageMaker):
    SM_CHANNEL_TRAINING: Path to training data
    SM_CHANNEL_VALIDATION: Path to validation data
    SM_MODEL_DIR: Path to save final model
    SM_OUTPUT_DATA_DIR: Path for additional outputs
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES: list[str] = ["shelf", "box", "pallet", "person", "forklift"]
NUM_CLASSES: int = len(CLASS_NAMES)
INPUT_HEIGHT: int = 544
INPUT_WIDTH: int = 960

# ---------------------------------------------------------------------------
# SageMaker environment
# ---------------------------------------------------------------------------
SM_CHANNEL_TRAINING = os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training")
SM_CHANNEL_VALIDATION = os.environ.get("SM_CHANNEL_VALIDATION", "/opt/ml/input/data/validation")
SM_MODEL_DIR = os.environ.get("SM_MODEL_DIR", "/opt/ml/model")
SM_OUTPUT_DATA_DIR = os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data")


# ---------------------------------------------------------------------------
# Data loading utilities
# ---------------------------------------------------------------------------

def _parse_annotation(json_path: str) -> list[dict[str, Any]]:
    """Parse a single bbox JSON annotation file.

    Expected JSON schema per image::

        {
            "image": "frame_00042.png",
            "annotations": [
                {"class": "box", "bbox": [x_min, y_min, x_max, y_max]},
                ...
            ]
        }

    Returns a list of annotation dicts with class_id added.
    """
    with open(json_path, "r") as fh:
        data = json.load(fh)

    annotations: list[dict[str, Any]] = []
    for ann in data.get("annotations", []):
        cls_name = ann["class"]
        if cls_name not in CLASS_NAMES:
            logger.warning("Unknown class '%s' in %s — skipping", cls_name, json_path)
            continue
        annotations.append(
            {
                "class_id": CLASS_NAMES.index(cls_name),
                "class_name": cls_name,
                "bbox": ann["bbox"],  # [x_min, y_min, x_max, y_max]
            }
        )
    return annotations


def load_dataset(data_dir: str) -> tuple[list[np.ndarray], list[list[dict[str, Any]]]]:
    """Load RGB images and bbox annotations from *data_dir*.

    Directory layout::

        data_dir/
            images/
                frame_00001.png
                ...
            annotations/
                frame_00001.json
                ...

    Returns (images, annotations) where each element is aligned by index.
    """
    try:
        from PIL import Image  # type: ignore[import-untyped]
    except ImportError:
        raise ImportError("Pillow is required — install it via `pip install Pillow`")

    images_dir = Path(data_dir) / "images"
    annotations_dir = Path(data_dir) / "annotations"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Annotation directory not found: {annotations_dir}")

    image_paths = sorted(images_dir.glob("*.png"))
    if not image_paths:
        image_paths = sorted(images_dir.glob("*.jpg"))

    logger.info("Found %d images in %s", len(image_paths), images_dir)

    images: list[np.ndarray] = []
    all_annotations: list[list[dict[str, Any]]] = []

    for img_path in image_paths:
        ann_path = annotations_dir / f"{img_path.stem}.json"
        if not ann_path.exists():
            logger.warning("No annotation for %s — skipping", img_path.name)
            continue

        img = Image.open(img_path).convert("RGB").resize((INPUT_WIDTH, INPUT_HEIGHT))
        images.append(np.array(img, dtype=np.float32) / 255.0)
        all_annotations.append(_parse_annotation(str(ann_path)))

    logger.info("Loaded %d image-annotation pairs", len(images))
    return images, all_annotations


# ---------------------------------------------------------------------------
# Model construction helpers
# ---------------------------------------------------------------------------

def _build_model(model_name: str, num_classes: int, pretrained_weights: str | None = None):
    """Build a DetectNet-v2-style detection model.

    The model consists of a ResNet-18 backbone (feature extractor) with a
    custom detection head that predicts bounding-box offsets and class
    logits for *num_classes* warehouse obstacle categories.
    """
    try:
        import torch
        import torch.nn as nn
        from torchvision import models as tv_models  # type: ignore[import-untyped]
    except ImportError:
        raise ImportError("PyTorch and torchvision are required")

    # --- backbone -----------------------------------------------------------
    backbone = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
    backbone_out_features = backbone.fc.in_features
    backbone.fc = nn.Identity()  # remove the classification head

    # --- detection head -----------------------------------------------------
    class DetectionHead(nn.Module):
        """Lightweight detection head predicting bboxes + class logits."""

        def __init__(self, in_features: int, n_classes: int, n_anchors: int = 9):
            super().__init__()
            self.n_classes = n_classes
            self.n_anchors = n_anchors

            self.fc1 = nn.Linear(in_features, 512)
            self.relu = nn.ReLU(inplace=True)
            self.dropout = nn.Dropout(0.3)

            # per-anchor: 4 bbox coords + n_classes scores
            self.fc_cls = nn.Linear(512, n_anchors * n_classes)
            self.fc_bbox = nn.Linear(512, n_anchors * 4)

        def forward(self, x):
            x = self.dropout(self.relu(self.fc1(x)))
            cls_logits = self.fc_cls(x)  # (B, n_anchors * n_classes)
            bbox_preds = self.fc_bbox(x)  # (B, n_anchors * 4)
            return cls_logits, bbox_preds

    class DetectNetV2(nn.Module):
        """Full detection model = backbone + head."""

        def __init__(self, backbone_: nn.Module, head: nn.Module):
            super().__init__()
            self.backbone = backbone_
            self.head = head

        def forward(self, x):
            features = self.backbone(x)
            return self.head(features)

    head = DetectionHead(backbone_out_features, num_classes)
    model = DetectNetV2(backbone, head)

    if pretrained_weights and Path(pretrained_weights).exists():
        import torch
        state_dict = torch.load(pretrained_weights, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
        logger.info("Loaded pretrained weights from %s", pretrained_weights)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model built — %s total params, %s trainable",
        f"{total_params:,}",
        f"{trainable_params:,}",
    )
    return model


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two boxes [x_min, y_min, x_max, y_max]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def compute_metrics(
    predictions: list[list[dict[str, Any]]],
    ground_truths: list[list[dict[str, Any]]],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute mAP, precision, and recall across all classes.

    Both *predictions* and *ground_truths* are lists (per image) of lists of
    dicts with keys ``class_id``, ``bbox``, and optionally ``score``.
    """
    tp_total = 0
    fp_total = 0
    fn_total = 0

    per_class_ap: dict[int, float] = {}

    for cls_id in range(NUM_CLASSES):
        tp_cls = 0
        fp_cls = 0
        fn_cls = 0

        for preds, gts in zip(predictions, ground_truths):
            pred_boxes = [p for p in preds if p["class_id"] == cls_id]
            gt_boxes = [g for g in gts if g["class_id"] == cls_id]
            matched_gt: set[int] = set()

            # sort predictions by score descending (if available)
            pred_boxes.sort(key=lambda p: p.get("score", 1.0), reverse=True)

            for pred in pred_boxes:
                best_iou = 0.0
                best_gt_idx = -1
                for gt_idx, gt in enumerate(gt_boxes):
                    iou = _compute_iou(
                        np.array(pred["bbox"]),
                        np.array(gt["bbox"]),
                    )
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx

                if best_iou >= iou_threshold and best_gt_idx not in matched_gt:
                    tp_cls += 1
                    matched_gt.add(best_gt_idx)
                else:
                    fp_cls += 1

            fn_cls += len(gt_boxes) - len(matched_gt)

        precision_cls = tp_cls / (tp_cls + fp_cls) if (tp_cls + fp_cls) > 0 else 0.0
        per_class_ap[cls_id] = precision_cls  # simplified AP proxy

        tp_total += tp_cls
        fp_total += fp_cls
        fn_total += fn_cls

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    mean_ap = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0

    return {"mAP": mean_ap, "precision": precision, "recall": recall}


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    """Run the full training pipeline."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # --- Data ---------------------------------------------------------------
    logger.info("Loading training data from %s", SM_CHANNEL_TRAINING)
    train_images, train_annotations = load_dataset(SM_CHANNEL_TRAINING)

    logger.info("Loading validation data from %s", SM_CHANNEL_VALIDATION)
    val_images, val_annotations = load_dataset(SM_CHANNEL_VALIDATION)

    # Convert images to tensors (N, C, H, W)
    train_tensor = torch.tensor(np.stack(train_images)).permute(0, 3, 1, 2)
    val_tensor = torch.tensor(np.stack(val_images)).permute(0, 3, 1, 2)

    # Simple target encoding — one-hot class + bbox for the first annotation
    def _encode_targets(annotations_list):
        cls_targets = []
        bbox_targets = []
        for anns in annotations_list:
            if anns:
                cls_targets.append(anns[0]["class_id"])
                bbox_targets.append(anns[0]["bbox"])
            else:
                cls_targets.append(0)
                bbox_targets.append([0.0, 0.0, 0.0, 0.0])
        return (
            torch.tensor(cls_targets, dtype=torch.long),
            torch.tensor(bbox_targets, dtype=torch.float32),
        )

    train_cls, train_bbox = _encode_targets(train_annotations)
    val_cls, val_bbox = _encode_targets(val_annotations)

    train_loader = DataLoader(
        TensorDataset(train_tensor, train_cls, train_bbox),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(val_tensor, val_cls, val_bbox),
        batch_size=args.batch_size,
        shuffle=False,
    )

    # --- Model --------------------------------------------------------------
    model = _build_model(args.model_name, NUM_CLASSES)
    model.to(device)

    cls_criterion = nn.CrossEntropyLoss()
    bbox_criterion = nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # --- Training -----------------------------------------------------------
    best_map = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_cls_loss = 0.0
        epoch_bbox_loss = 0.0
        start_time = time.time()

        for batch_imgs, batch_cls, batch_bbox in train_loader:
            batch_imgs = batch_imgs.to(device)
            batch_cls = batch_cls.to(device)
            batch_bbox = batch_bbox.to(device)

            optimizer.zero_grad()
            cls_logits, bbox_preds = model(batch_imgs)

            # Use first anchor's predictions for the simplified training
            cls_logits_anchor0 = cls_logits[:, :NUM_CLASSES]
            bbox_preds_anchor0 = bbox_preds[:, :4]

            loss_cls = cls_criterion(cls_logits_anchor0, batch_cls)
            loss_bbox = bbox_criterion(bbox_preds_anchor0, batch_bbox)
            loss = loss_cls + loss_bbox

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_cls_loss += loss_cls.item()
            epoch_bbox_loss += loss_bbox.item()

        scheduler.step()

        n_batches = len(train_loader)
        elapsed = time.time() - start_time
        logger.info(
            "Epoch %03d/%03d | loss=%.4f (cls=%.4f, bbox=%.4f) | lr=%.2e | %.1fs",
            epoch,
            args.epochs,
            epoch_loss / n_batches,
            epoch_cls_loss / n_batches,
            epoch_bbox_loss / n_batches,
            scheduler.get_last_lr()[0],
            elapsed,
        )

        # --- Validation -----------------------------------------------------
        if epoch % 5 == 0 or epoch == args.epochs:
            model.eval()
            all_preds: list[list[dict[str, Any]]] = []
            all_gts: list[list[dict[str, Any]]] = val_annotations

            with torch.no_grad():
                for batch_imgs, _, _ in val_loader:
                    batch_imgs = batch_imgs.to(device)
                    cls_logits, bbox_preds = model(batch_imgs)

                    cls_logits_anchor0 = cls_logits[:, :NUM_CLASSES]
                    bbox_preds_anchor0 = bbox_preds[:, :4]

                    pred_classes = torch.argmax(cls_logits_anchor0, dim=1)
                    pred_scores = torch.softmax(cls_logits_anchor0, dim=1).max(dim=1).values

                    for i in range(batch_imgs.size(0)):
                        all_preds.append(
                            [
                                {
                                    "class_id": pred_classes[i].item(),
                                    "bbox": bbox_preds_anchor0[i].cpu().numpy().tolist(),
                                    "score": pred_scores[i].item(),
                                }
                            ]
                        )

            # Trim all_gts to match accumulated predictions
            metrics = compute_metrics(all_preds, all_gts[: len(all_preds)])
            logger.info(
                "  Validation — mAP=%.4f  precision=%.4f  recall=%.4f",
                metrics["mAP"],
                metrics["precision"],
                metrics["recall"],
            )

            if metrics["mAP"] > best_map:
                best_map = metrics["mAP"]
                logger.info("  New best mAP: %.4f — saving checkpoint", best_map)
                torch.save(model.state_dict(), os.path.join(SM_MODEL_DIR, "best_model.pth"))

    # --- Save final model ---------------------------------------------------
    logger.info("Saving final model to %s", SM_MODEL_DIR)
    torch.save(model.state_dict(), os.path.join(SM_MODEL_DIR, "model.pth"))

    # --- Export to ONNX -----------------------------------------------------
    onnx_path = os.path.join(SM_MODEL_DIR, "model.onnx")
    logger.info("Exporting model to ONNX: %s", onnx_path)
    model.eval()
    dummy_input = torch.randn(1, 3, INPUT_HEIGHT, INPUT_WIDTH, device=device)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["cls_logits", "bbox_preds"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "cls_logits": {0: "batch_size"},
            "bbox_preds": {0: "batch_size"},
        },
        opset_version=17,
    )
    logger.info("ONNX export complete — %s", onnx_path)

    # --- Save class mapping -------------------------------------------------
    class_map_path = os.path.join(SM_MODEL_DIR, "class_names.json")
    with open(class_map_path, "w") as fh:
        json.dump(CLASS_NAMES, fh)
    logger.info("Saved class mapping to %s", class_map_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Perception model training for SageMaker")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument(
        "--model-name",
        type=str,
        default="detectnet_v2",
        help="Model architecture name",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger.info("Starting perception training — %s", vars(args))
    train(args)
    logger.info("Training complete.")
