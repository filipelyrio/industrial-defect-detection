"""Validated configuration loading for reproducible CV experiments."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    cnn_image_size: int
    cnn_epochs: int
    cnn_batch_size: int
    cnn_lr: float
    yolo_weights: str
    yolo_image_size: int
    yolo_epochs: int
    yolo_batch_size: int
    clahe_clip_limit: float
    clahe_tile_grid: int
    conf_threshold: float
    iou_threshold: float
    latency_warmup: int
    latency_runs: int

    def __post_init__(self) -> None:
        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(not math.isfinite(r) or r <= 0 for r in ratios):
            raise ValueError("Split ratios must be finite positive numbers")
        if not math.isclose(sum(ratios), 1.0, abs_tol=1e-6):
            raise ValueError(f"Split ratios must sum to 1.0, got {sum(ratios):.6f}")
        if min(self.cnn_image_size, self.yolo_image_size) < 32:
            raise ValueError("Image sizes must be >= 32 pixels")
        if min(self.cnn_epochs, self.yolo_epochs, self.cnn_batch_size, self.yolo_batch_size) < 1:
            raise ValueError("Epochs and batch sizes must be >= 1")
        if not math.isfinite(self.cnn_lr) or self.cnn_lr <= 0:
            raise ValueError("Learning rate must be finite and positive")
        if not math.isfinite(self.clahe_clip_limit) or self.clahe_clip_limit <= 0:
            raise ValueError("CLAHE clip limit must be finite and positive")
        if self.clahe_tile_grid < 1:
            raise ValueError("CLAHE tile grid size must be >= 1")
        if not (0.0 < self.conf_threshold < 1.0) or not (0.0 < self.iou_threshold <= 1.0):
            raise ValueError("Thresholds must be within valid (0, 1] bounds")
        if self.latency_warmup < 0 or self.latency_runs < 1:
            raise ValueError("Latency benchmark requires warmup >= 0 and runs >= 1")


def load_config(path: str | Path = "configs/experiment.toml") -> ExperimentConfig:
    return ExperimentConfig(**tomllib.loads(Path(path).read_text(encoding="utf-8")))
