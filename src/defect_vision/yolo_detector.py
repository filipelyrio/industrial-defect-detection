"""Controlled Ultralytics YOLO training and evaluation over a frozen NEU-DET split."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from . import CLASS_TO_ID
from .config import ExperimentConfig
from .metrics import (
    Detection,
    GroundTruth,
    benchmark_latency,
    evaluate_detections,
    extract_error_cases,
)


def _load_ground_truths(variant_dir: Path, split: str) -> tuple[list[dict], list[GroundTruth]]:
    manifest = json.loads((variant_dir / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["splits"][split]
    gts: list[GroundTruth] = []
    for item in items:
        for box in item["boxes"]:
            gts.append(
                GroundTruth(
                    image_id=item["sample_id"],
                    class_id=CLASS_TO_ID[box["class_name"]],
                    box=(
                        float(box["xmin"]),
                        float(box["ymin"]),
                        float(box["xmax"]),
                        float(box["ymax"]),
                    ),
                )
            )
    return items, gts


def train_and_evaluate_yolo(
    variant_dir: Path, output_dir: Path, cfg: ExperimentConfig
) -> tuple[dict, dict[str, list[dict]]]:
    """Train YOLO on the prepared split and compute test mAP, latency, and FP/FN errors."""
    from ultralytics import YOLO

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(cfg.yolo_weights)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_res = model.train(
        data=str((variant_dir / "dataset.yaml").resolve()),
        epochs=cfg.yolo_epochs,
        imgsz=cfg.yolo_image_size,
        batch=cfg.yolo_batch_size,
        seed=cfg.seed,
        deterministic=True,
        device=device,
        project=str(output_dir.resolve()),
        name="yolo_train",
        exist_ok=True,
        verbose=False,
    )
    best_weights = Path(train_res.save_dir) / "weights" / "best.pt"
    detector = YOLO(str(best_weights if best_weights.exists() else cfg.yolo_weights))

    test_items, ground_truths = _load_ground_truths(variant_dir, "test")
    predictions: list[Detection] = []
    for item in test_items:
        img_path = variant_dir / "images" / "test" / f"{item['sample_id']}.png"
        results = detector.predict(
            source=str(img_path),
            imgsz=cfg.yolo_image_size,
            conf=cfg.conf_threshold,
            iou=cfg.iou_threshold,
            device=device,
            verbose=False,
        )
        for res in results:
            if res.boxes is None:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            cls_ids = res.boxes.cls.cpu().numpy().astype(int)
            confs = res.boxes.conf.cpu().numpy()
            for box, cid, score in zip(xyxy, cls_ids, confs, strict=True):
                predictions.append(
                    Detection(
                        image_id=item["sample_id"],
                        class_id=int(cid),
                        score=float(score),
                        box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    )
                )

    metrics = evaluate_detections(predictions, ground_truths)
    error_cases = extract_error_cases(predictions, ground_truths, iou_threshold=cfg.iou_threshold)

    sample_img = np.zeros((cfg.yolo_image_size, cfg.yolo_image_size, 3), dtype=np.uint8)
    if test_items:
        first_path = variant_dir / "images" / "test" / f"{test_items[0]['sample_id']}.png"
        loaded = cv2.imread(str(first_path), cv2.IMREAD_COLOR)
        if loaded is not None:
            sample_img = loaded

    def _infer() -> None:
        detector.predict(
            source=sample_img,
            imgsz=cfg.yolo_image_size,
            conf=cfg.conf_threshold,
            device=device,
            verbose=False,
        )

    latency = benchmark_latency(_infer, warmup=cfg.latency_warmup, runs=cfg.latency_runs)
    summary = {
        "model": f"Ultralytics YOLO ({cfg.yolo_weights})",
        "device": "cuda" if device != "cpu" else "cpu",
        "test": metrics,
        "error_counts": {
            "false_positives": len(error_cases["false_positives"]),
            "false_negatives": len(error_cases["false_negatives"]),
        },
        "latency": latency,
    }
    return summary, error_cases
