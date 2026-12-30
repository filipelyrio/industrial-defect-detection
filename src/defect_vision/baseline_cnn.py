"""Study / Research Exploration: PyTorch CNN baseline for steel defect classification."""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import CLASS_TO_ID, CLASSES
from .config import ExperimentConfig
from .metrics import benchmark_latency, classification_summary
from .preprocess import to_cnn_tensor_array


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DefectCNN(nn.Module):
    """Compact 4-block CNN for 6-class steel surface defect classification."""

    def __init__(self, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ManifestImageDataset(Dataset):
    """Loads prepared images from a frozen split manifest for image-level classification."""

    def __init__(self, variant_dir: Path, split: str, image_size: int) -> None:
        manifest = json.loads((variant_dir / "manifest.json").read_text(encoding="utf-8"))
        self.records: list[tuple[Path, int, str]] = [
            (
                variant_dir / "images" / split / f"{item['sample_id']}.png",
                CLASS_TO_ID[item["primary_class"]],
                item["sample_id"],
            )
            for item in manifest["splits"][split]
        ]
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        img_path, label, sample_id = self.records[idx]
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Missing prepared image: {img_path}")
        arr = to_cnn_tensor_array(image, self.image_size)
        return torch.from_numpy(arr), label, sample_id


@torch.no_grad()
def evaluate_cnn(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[dict, list[dict]]:
    """Run deterministic evaluation and collect misclassified samples."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    errors: list[dict] = []
    for images, labels, sample_ids in loader:
        logits = model(images.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        for sid, truth, pred, prob_row in zip(
            sample_ids, labels.tolist(), preds.tolist(), probs, strict=True
        ):
            y_true.append(truth)
            y_pred.append(pred)
            if truth != pred:
                errors.append(
                    {
                        "image_id": sid,
                        "true_class": CLASSES[truth],
                        "predicted_class": CLASSES[pred],
                        "confidence": round(float(prob_row[pred]), 4),
                    }
                )
    return classification_summary(y_true, y_pred), errors


def train_and_evaluate_cnn(
    variant_dir: Path, output_dir: Path, cfg: ExperimentConfig
) -> tuple[dict, list[dict]]:
    """Train the PyTorch CNN baseline with fixed seed and evaluate on the held-out test split."""
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = ManifestImageDataset(variant_dir, "train", cfg.cnn_image_size)
    val_ds = ManifestImageDataset(variant_dir, "val", cfg.cnn_image_size)
    test_ds = ManifestImageDataset(variant_dir, "test", cfg.cnn_image_size)

    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.cnn_batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.cnn_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.cnn_batch_size, shuffle=False)

    model = DefectCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.cnn_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.cnn_epochs))
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "baseline_cnn.pt"

    for _ in range(cfg.cnn_epochs):
        model.train()
        for images, labels, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_metrics, _ = evaluate_cnn(model, val_loader, device)
        if val_metrics["macro_f1"] >= best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {"state_dict": model.state_dict(), "image_size": cfg.cnn_image_size},
                checkpoint,
            )

    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(payload["state_dict"])
    test_metrics, errors = evaluate_cnn(model, test_loader, device)

    dummy = torch.zeros((1, 1, cfg.cnn_image_size, cfg.cnn_image_size), device=device)

    @torch.no_grad()
    def _infer() -> None:
        model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

    latency = benchmark_latency(_infer, warmup=cfg.latency_warmup, runs=cfg.latency_runs)
    summary = {
        "model": "DefectCNN (PyTorch Study / Research Exploration)",
        "device": device.type,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_val_macro_f1": best_val_f1,
        "test": test_metrics,
        "latency": latency,
    }
    return summary, errors
