"""Pascal VOC parsing, duplicate-guarded stratified splitting, and YOLO export."""

import hashlib
import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from . import CLASS_TO_ID, CLASSES
from .config import ExperimentConfig
from .preprocess import AblationMode, apply_preprocessing

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class BoundingBox:
    class_name: str
    class_id: int
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    def to_yolo(self, width: int, height: int) -> tuple[int, float, float, float, float]:
        x1 = max(0.0, min(self.xmin, float(width)))
        y1 = max(0.0, min(self.ymin, float(height)))
        x2 = max(x1, min(self.xmax, float(width)))
        y2 = max(y1, min(self.ymax, float(height)))
        xc = ((x1 + x2) / 2.0) / width
        yc = ((y1 + y2) / 2.0) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        return self.class_id, xc, yc, bw, bh


@dataclass(frozen=True)
class Sample:
    sample_id: str
    image_path: str
    xml_path: str
    primary_class: str
    width: int
    height: int
    sha256: str
    dhash: str
    boxes: tuple[BoundingBox, ...]


def compute_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compute_dhash(image: np.ndarray, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash to flag near-duplicate surface crops."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if bit else "0" for bit in diff.flatten())
    return f"{int(bits, 2):016x}"


def parse_voc_xml(xml_path: Path) -> tuple[int, int, tuple[BoundingBox, ...]]:
    """Parse a Pascal VOC XML annotation file into validated bounding boxes."""
    root = ET.parse(xml_path).getroot()
    size_node = root.find("size")
    width = int(size_node.findtext("width", default="0")) if size_node is not None else 0
    height = int(size_node.findtext("height", default="0")) if size_node is not None else 0
    boxes: list[BoundingBox] = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().lower()
        if raw_name not in CLASS_TO_ID:
            raise ValueError(f"Unknown defect class '{raw_name}' in {xml_path}")
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", default="0"))
        ymin = float(bnd.findtext("ymin", default="0"))
        xmax = float(bnd.findtext("xmax", default="0"))
        ymax = float(bnd.findtext("ymax", default="0"))
        if xmax <= xmin or ymax <= ymin:
            continue
        boxes.append(BoundingBox(raw_name, CLASS_TO_ID[raw_name], xmin, ymin, xmax, ymax))
    return width, height, tuple(boxes)


def discover_neu_det(data_dir: Path) -> list[Sample]:
    """Discover images and matching Pascal VOC XMLs anywhere under `data_dir`."""
    xml_by_stem = {p.stem: p for p in sorted(data_dir.rglob("*.xml"))}
    samples: list[Sample] = []
    for img_path in sorted(data_dir.rglob("*")):
        if img_path.suffix.lower() not in IMAGE_SUFFIXES or not img_path.is_file():
            continue
        xml_path = xml_by_stem.get(img_path.stem)
        if xml_path is None:
            continue
        width, height, boxes = parse_voc_xml(xml_path)
        if not boxes:
            continue
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {img_path}")
        img_h, img_w = image.shape[:2]
        width = width or img_w
        height = height or img_h
        # Majority box class defines the stratification label for image-level splitting.
        counts: dict[str, int] = defaultdict(int)
        for box in boxes:
            counts[box.class_name] += 1
        primary = max(counts.items(), key=lambda item: (item[1], -CLASS_TO_ID[item[0]]))[0]
        samples.append(
            Sample(
                sample_id=img_path.stem,
                image_path=str(img_path.resolve()),
                xml_path=str(xml_path.resolve()),
                primary_class=primary,
                width=width,
                height=height,
                sha256=compute_sha256(img_path),
                dhash=compute_dhash(image),
                boxes=boxes,
            )
        )
    if not samples:
        raise FileNotFoundError(
            f"No paired image + Pascal VOC XML samples found under {data_dir}. "
            "See DATA_LICENSE.md for NEU-DET download instructions."
        )
    return samples


def deduplicate_samples(samples: list[Sample]) -> tuple[list[Sample], list[dict[str, str]]]:
    """Remove byte-identical duplicates (e.g. NEU-DET's known patches_105 duplicate)."""
    seen_sha: dict[str, str] = {}
    unique: list[Sample] = []
    removed: list[dict[str, str]] = []
    for sample in sorted(samples, key=lambda s: s.sample_id):
        if sample.sha256 in seen_sha:
            removed.append(
                {
                    "dropped_id": sample.sample_id,
                    "kept_id": seen_sha[sample.sha256],
                    "reason": "sha256_exact_duplicate",
                }
            )
            continue
        seen_sha[sample.sha256] = sample.sample_id
        unique.append(sample)
    return unique, removed


def build_splits(
    samples: list[Sample], cfg: ExperimentConfig
) -> tuple[dict[str, list[Sample]], list[dict[str, str]]]:
    """Construct leakage-free stratified train/val/test splits grouped by perceptual dHash."""
    unique, removed = deduplicate_samples(samples)
    rng = random.Random(cfg.seed)

    # Group near-duplicate dHash clusters so visually identical crops never cross splits.
    by_class_clusters: dict[str, list[list[Sample]]] = defaultdict(list)
    clusters: dict[str, list[Sample]] = defaultdict(list)
    for sample in unique:
        clusters[sample.dhash].append(sample)
    for cluster in clusters.values():
        primary = cluster[0].primary_class
        by_class_clusters[primary].append(cluster)

    splits: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    for cls_name in CLASSES:
        cls_clusters = by_class_clusters.get(cls_name, [])
        if not cls_clusters:
            continue
        rng.shuffle(cls_clusters)
        total = sum(len(c) for c in cls_clusters)
        n_test = max(1, round(total * cfg.test_ratio)) if total >= 3 else 0
        n_val = max(1, round(total * cfg.val_ratio)) if total >= 3 else 0
        counts = {"test": 0, "val": 0, "train": 0}
        for cluster in cls_clusters:
            if counts["test"] < n_test:
                target = "test"
            elif counts["val"] < n_val:
                target = "val"
            else:
                target = "train"
            splits[target].extend(cluster)
            counts[target] += len(cluster)

    verify_no_leakage(splits)
    return splits, removed


def verify_no_leakage(splits: dict[str, list[Sample]]) -> None:
    """Assert zero overlap of sample IDs, SHA-256 digests, or dHash clusters across splits."""
    names = ("train", "val", "test")
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ids_a = {s.sample_id for s in splits[a]}
            ids_b = {s.sample_id for s in splits[b]}
            if ids_a & ids_b:
                raise AssertionError(f"Sample ID leakage between {a} and {b}: {ids_a & ids_b}")
            sha_a = {s.sha256 for s in splits[a]}
            sha_b = {s.sha256 for s in splits[b]}
            if sha_a & sha_b:
                raise AssertionError(f"SHA-256 duplicate leakage between {a} and {b}")
            dhash_a = {s.dhash for s in splits[a]}
            dhash_b = {s.dhash for s in splits[b]}
            if dhash_a & dhash_b:
                raise AssertionError(f"Perceptual dHash leakage between {a} and {b}")


def export_prepared_dataset(
    splits: dict[str, list[Sample]],
    removed: list[dict[str, str]],
    output_dir: Path,
    cfg: ExperimentConfig,
    ablation: AblationMode = "raw",
) -> Path:
    """Write preprocessed images, YOLO labels, dataset.yaml, and frozen split manifest."""
    variant_dir = output_dir / ablation
    for split_name, split_samples in splits.items():
        img_dir = variant_dir / "images" / split_name
        lbl_dir = variant_dir / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for sample in split_samples:
            raw_img = cv2.imread(sample.image_path, cv2.IMREAD_COLOR)
            if raw_img is None:
                raise ValueError(f"Unable to read {sample.image_path}")
            proc = apply_preprocessing(
                raw_img,
                mode=ablation,
                clip_limit=cfg.clahe_clip_limit,
                tile_grid=cfg.clahe_tile_grid,
            )
            cv2.imwrite(str(img_dir / f"{sample.sample_id}.png"), proc)
            lines = []
            for box in sample.boxes:
                cid, xc, yc, bw, bh = box.to_yolo(sample.width, sample.height)
                if bw > 0 and bh > 0:
                    lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (lbl_dir / f"{sample.sample_id}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )

    yaml_lines = [
        f"path: {variant_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        *[f"  {idx}: {name}" for idx, name in enumerate(CLASSES)],
    ]
    yaml_path = variant_dir / "dataset.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest = {
        "seed": cfg.seed,
        "ablation": ablation,
        "removed_duplicates": removed,
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": {k: [asdict(s) for s in v] for k, v in splits.items()},
    }
    (variant_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return yaml_path
