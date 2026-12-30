from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from defect_vision import CLASSES
from defect_vision.api import BoxPrediction, app
from defect_vision.baseline_cnn import DefectCNN, train_and_evaluate_cnn
from defect_vision.config import load_config
from defect_vision.dataset import (
    build_splits,
    discover_neu_det,
    export_prepared_dataset,
    parse_voc_xml,
    verify_no_leakage,
)
from defect_vision.metrics import (
    Detection,
    GroundTruth,
    benchmark_latency,
    box_iou,
    classification_summary,
    evaluate_detections,
    extract_error_cases,
)
from defect_vision.preprocess import apply_preprocessing, decode_image, to_cnn_tensor_array

CFG = load_config()


def _write_synthetic_neu_det(root: Path, per_class: int = 5, add_duplicate: bool = True) -> None:
    """Create a tiny synthetic NEU-DET-formatted dataset for deterministic offline tests."""
    img_dir = root / "IMAGES"
    ann_dir = root / "ANNOTATIONS"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    sample_for_dup: tuple[Path, Path] | None = None
    for cls_idx, cls_name in enumerate(CLASSES):
        for idx in range(per_class):
            stem = f"{cls_name}_{idx}"
            # Distinct spatial intensity patterns per class + unique noise so dHashes differ.
            canvas = rng.integers(30, 220, size=(200, 200), dtype=np.uint8)
            cv2.rectangle(canvas, (20 + cls_idx * 15, 25), (90 + cls_idx * 15, 110), 240, -1)
            img_path = img_dir / f"{stem}.png"
            cv2.imwrite(str(img_path), canvas)

            xml_content = (
                "<annotation>"
                f"<filename>{stem}.png</filename>"
                "<size><width>200</width><height>200</height><depth>1</depth></size>"
                "<object>"
                f"<name>{cls_name}</name>"
                "<bndbox>"
                f"<xmin>{20 + cls_idx * 15}</xmin><ymin>25</ymin>"
                f"<xmax>{90 + cls_idx * 15}</xmax><ymax>110</ymax>"
                "</bndbox>"
                "</object>"
                "</annotation>"
            )
            xml_path = ann_dir / f"{stem}.xml"
            xml_path.write_text(xml_content, encoding="utf-8")
            if cls_name == "patches" and idx == 0:
                sample_for_dup = (img_path, xml_path)

    if add_duplicate and sample_for_dup is not None:
        src_img, src_xml = sample_for_dup
        (img_dir / "patches_duplicate.png").write_bytes(src_img.read_bytes())
        (ann_dir / "patches_duplicate.xml").write_text(
            src_xml.read_text(encoding="utf-8"), encoding="utf-8"
        )


def test_config_validation():
    assert CFG.seed == 42
    with pytest.raises(ValueError, match="sum to 1.0"):
        replace(CFG, train_ratio=0.8, val_ratio=0.2, test_ratio=0.2)
    with pytest.raises(ValueError):
        replace(CFG, cnn_lr=float("nan"))


def test_preprocessing_raw_and_clahe():
    gray = np.linspace(40, 180, 64 * 64, dtype=np.uint8).reshape(64, 64)
    raw = apply_preprocessing(gray, mode="raw")
    clahe = apply_preprocessing(gray, mode="clahe", clip_limit=2.0, tile_grid=8)
    assert raw.shape == (64, 64, 3) and clahe.shape == (64, 64, 3)
    assert not np.array_equal(raw, clahe)
    tensor_arr = to_cnn_tensor_array(clahe, size=32)
    assert tensor_arr.shape == (1, 32, 32) and tensor_arr.dtype == np.float32
    assert 0.0 <= float(tensor_arr.min()) <= float(tensor_arr.max()) <= 1.0

    ok, encoded = cv2.imencode(".png", raw)
    assert ok
    decoded = decode_image(encoded.tobytes())
    assert decoded.shape == (64, 64, 3)
    with pytest.raises(ValueError):
        decode_image(b"")


def test_voc_parsing_deduplication_and_leakage_free_split(tmp_path: Path):
    raw_dir = tmp_path / "NEU-DET"
    _write_synthetic_neu_det(raw_dir, per_class=5, add_duplicate=True)

    first_xml = raw_dir / "ANNOTATIONS" / "crazing_0.xml"
    width, height, boxes = parse_voc_xml(first_xml)
    assert (width, height) == (200, 200) and len(boxes) == 1
    assert boxes[0].class_name == "crazing"

    samples = discover_neu_det(raw_dir)
    assert len(samples) == len(CLASSES) * 5 + 1

    splits, removed = build_splits(samples, CFG)
    assert len(removed) == 1 and removed[0]["reason"] == "sha256_exact_duplicate"
    assert sum(len(v) for v in splits.values()) == len(CLASSES) * 5
    verify_no_leakage(splits)

    prepared_dir = tmp_path / "prepared"
    yaml_path = export_prepared_dataset(splits, removed, prepared_dir, CFG, ablation="raw")
    assert yaml_path.exists()
    assert (prepared_dir / "raw" / "manifest.json").exists()


def test_verify_no_leakage_catches_overlap(tmp_path: Path):
    raw_dir = tmp_path / "NEU-DET"
    _write_synthetic_neu_det(raw_dir, per_class=3, add_duplicate=False)
    samples = discover_neu_det(raw_dir)
    leaked = {"train": [samples[0]], "val": [samples[0]], "test": [samples[1]]}
    with pytest.raises(AssertionError, match="leakage"):
        verify_no_leakage(leaked)


def test_detection_metrics_and_error_extraction():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    gts = [
        GroundTruth("img1", 0, (10, 10, 50, 50)),
        GroundTruth("img2", 1, (20, 20, 60, 60)),
    ]
    preds = [
        Detection("img1", 0, 0.95, (10, 10, 50, 50)),
        Detection("img2", 0, 0.80, (20, 20, 60, 60)),  # class confusion on img2
    ]
    det_metrics = evaluate_detections(preds, gts)
    assert det_metrics["per_class"]["crazing"]["ap@0.5"] == pytest.approx(1.0)
    assert det_metrics["per_class"]["inclusion"]["ap@0.5"] == 0.0
    assert det_metrics["mAP@0.5"] == pytest.approx(0.5)

    errors = extract_error_cases(preds, gts)
    assert len(errors["false_positives"]) == 1
    assert errors["false_positives"][0]["confused_with"] == "inclusion"
    assert len(errors["false_negatives"]) == 1
    assert errors["false_negatives"][0]["true_class"] == "inclusion"


def test_classification_summary_and_latency_benchmark():
    summary = classification_summary([0, 1, 1, 2], [0, 1, 0, 2])
    assert summary["accuracy"] == pytest.approx(0.75)
    assert summary["confusion_matrix"]["matrix"][1][0] == 1
    latency = benchmark_latency(lambda: 1 + 1, warmup=1, runs=5)
    assert latency["p50_ms"] >= 0.0 and latency["fps"] > 0.0


def test_pytorch_cnn_baseline_trains_and_evaluates_offline(tmp_path: Path):
    raw_dir = tmp_path / "NEU-DET"
    _write_synthetic_neu_det(raw_dir, per_class=4, add_duplicate=False)
    samples = discover_neu_det(raw_dir)
    fast_cfg = replace(
        CFG,
        cnn_image_size=32,
        cnn_epochs=2,
        cnn_batch_size=8,
        latency_warmup=1,
        latency_runs=3,
    )
    splits, removed = build_splits(samples, fast_cfg)
    prepared = tmp_path / "prepared"
    export_prepared_dataset(splits, removed, prepared, fast_cfg, ablation="raw")

    model = DefectCNN()
    assert sum(p.numel() for p in model.parameters()) > 0

    summary, errors = train_and_evaluate_cnn(prepared / "raw", tmp_path / "runs", fast_cfg)
    assert (tmp_path / "runs" / "baseline_cnn.pt").exists()
    assert 0.0 <= summary["test"]["accuracy"] <= 1.0
    assert summary["latency"]["p50_ms"] >= 0.0
    assert isinstance(errors, list)


def test_api_readiness_and_prediction(monkeypatch):
    monkeypatch.delattr(app.state, "predictor", raising=False)
    client = TestClient(app)

    unready = client.get("/health")
    assert unready.status_code == 503
    assert unready.json() == {"ready": False, "backend": None}

    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", img)
    assert ok

    assert (
        client.post(
            "/predict", files={"file": ("steel.png", encoded.tobytes(), "image/png")}
        ).status_code
        == 503
    )

    fake = SimpleNamespace(
        backend="ultralytics-yolo",
        predict=lambda arr: [
            BoxPrediction(class_name="scratches", confidence=0.91, box=[1, 2, 30, 40])
        ],
    )
    monkeypatch.setattr(app.state, "predictor", fake, raising=False)
    assert client.get("/health").json() == {"ready": True, "backend": "ultralytics-yolo"}

    resp = client.post(
        "/predict?preprocessing=clahe",
        files={"file": ("steel.png", encoded.tobytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["preprocessing"] == "clahe"
    assert body["predictions"][0]["class_name"] == "scratches"

    bad = client.post("/predict", files={"file": ("bad.png", b"not-an-image", "image/png")})
    assert bad.status_code == 422
