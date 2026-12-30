"""Detection mAP, classification metrics, confusion matrices, and error extraction."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import CLASSES


@dataclass(frozen=True)
class Detection:
    image_id: str
    class_id: int
    score: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class GroundTruth:
    image_id: str
    class_id: int
    box: tuple[float, float, float, float]


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _ap_for_class(
    preds: list[Detection],
    gts: list[GroundTruth],
    iou_threshold: float,
) -> tuple[float, float, float]:
    """Compute interpolated AP, precision, and recall for a single class."""
    if not gts:
        return (0.0, 0.0, 0.0)
    if not preds:
        return (0.0, 0.0, 0.0)

    ordered = sorted(preds, key=lambda d: -d.score)
    gt_by_image: dict[str, list[GroundTruth]] = {}
    for g in gts:
        gt_by_image.setdefault(g.image_id, []).append(g)
    matched: dict[str, list[bool]] = {
        img: [False] * len(items) for img, items in gt_by_image.items()
    }

    tp = np.zeros(len(ordered), dtype=np.float64)
    fp = np.zeros(len(ordered), dtype=np.float64)
    for idx, det in enumerate(ordered):
        candidates = gt_by_image.get(det.image_id, [])
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(candidates):
            if matched[det.image_id][j]:
                continue
            iou = box_iou(det.box, gt.box)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            tp[idx] = 1.0
            matched[det.image_id][best_j] = True
        else:
            fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / len(gts)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    changes = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[changes + 1] - mrec[changes]) * mpre[changes + 1]))
    return ap, float(precisions[-1]), float(recalls[-1])


def evaluate_detections(
    predictions: list[Detection],
    ground_truths: list[GroundTruth],
    class_names: tuple[str, ...] = CLASSES,
) -> dict:
    """Compute mAP@0.5, mAP@0.5:0.95, and per-class precision/recall/AP@0.5."""
    thresholds = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    per_class: dict[str, dict[str, float]] = {}
    ap50_values: list[float] = []
    ap50_95_values: list[float] = []

    for cid, name in enumerate(class_names):
        cls_preds = [p for p in predictions if p.class_id == cid]
        cls_gts = [g for g in ground_truths if g.class_id == cid]
        ap50, prec, rec = _ap_for_class(cls_preds, cls_gts, 0.50)
        aps = [_ap_for_class(cls_preds, cls_gts, thr)[0] for thr in thresholds]
        mean_ap = float(np.mean(aps))
        per_class[name] = {
            "ap@0.5": ap50,
            "ap@0.5:0.95": mean_ap,
            "precision": prec,
            "recall": rec,
            "support": len(cls_gts),
        }
        if cls_gts:
            ap50_values.append(ap50)
            ap50_95_values.append(mean_ap)

    return {
        "mAP@0.5": float(np.mean(ap50_values)) if ap50_values else 0.0,
        "mAP@0.5:0.95": float(np.mean(ap50_95_values)) if ap50_95_values else 0.0,
        "per_class": per_class,
    }


def extract_error_cases(
    predictions: list[Detection],
    ground_truths: list[GroundTruth],
    *,
    iou_threshold: float = 0.50,
    class_names: tuple[str, ...] = CLASSES,
) -> dict[str, list[dict]]:
    """Collect unmatched predictions (FP) and missed ground truths (FN) for error analysis."""
    gt_by_image: dict[str, list[GroundTruth]] = {}
    for g in ground_truths:
        gt_by_image.setdefault(g.image_id, []).append(g)
    matched: dict[str, list[bool]] = {
        img: [False] * len(items) for img, items in gt_by_image.items()
    }

    false_positives: list[dict] = []
    for det in sorted(predictions, key=lambda d: -d.score):
        candidates = gt_by_image.get(det.image_id, [])
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(candidates):
            if matched[det.image_id][j] or gt.class_id != det.class_id:
                continue
            iou = box_iou(det.box, gt.box)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            matched[det.image_id][best_j] = True
        else:
            # Check if this box overlapped a ground truth of a different class (class confusion).
            confused_with = None
            for gt in candidates:
                if box_iou(det.box, gt.box) >= iou_threshold and gt.class_id != det.class_id:
                    confused_with = class_names[gt.class_id]
                    break
            false_positives.append(
                {
                    "image_id": det.image_id,
                    "predicted_class": class_names[det.class_id],
                    "score": round(det.score, 4),
                    "box": [round(v, 1) for v in det.box],
                    "confused_with": confused_with,
                }
            )

    false_negatives: list[dict] = []
    for image_id, gts in gt_by_image.items():
        for j, gt in enumerate(gts):
            if not matched[image_id][j]:
                false_negatives.append(
                    {
                        "image_id": image_id,
                        "true_class": class_names[gt.class_id],
                        "box": [round(v, 1) for v in gt.box],
                    }
                )
    return {"false_positives": false_positives, "false_negatives": false_negatives}


def classification_summary(
    y_true: list[int], y_pred: list[int], class_names: tuple[str, ...] = CLASSES
) -> dict:
    """Compute accuracy, per-class precision/recall/F1, macro-F1, and confusion matrix."""
    n_cls = len(class_names)
    matrix = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred, strict=True):
        matrix[t, p] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for idx, name in enumerate(class_names):
        tp = int(matrix[idx, idx])
        fp = int(matrix[:, idx].sum() - tp)
        fn = int(matrix[idx, :].sum() - tp)
        support = int(matrix[idx, :].sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[name] = {
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
        }
        if support > 0:
            f1s.append(f1)

    total = len(y_true)
    accuracy = float(np.trace(matrix) / total) if total else 0.0
    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(class_names),
            "matrix": matrix.tolist(),
        },
    }


def benchmark_latency(
    fn: Callable[[], object], *, warmup: int = 5, runs: int = 50
) -> dict[str, float]:
    """Measure sequential wall-clock inference latency (p50, p95, throughput FPS)."""
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(runs):
        start = perf_counter()
        fn()
        times_ms.append((perf_counter() - start) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    return {
        "p50_ms": float(np.percentile(times_ms, 50)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "mean_ms": mean_ms,
        "fps": 1000.0 / mean_ms if mean_ms > 0 else 0.0,
    }
