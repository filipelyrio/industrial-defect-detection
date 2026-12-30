# Experimental protocol

## 1. Dataset and leakage controls

This study targets the public **NEU Surface Defect Database (NEU-DET)** (1,800 grayscale 200×200 images across six hot-rolled steel surface defect classes with Pascal VOC XML bounding boxes; see [DATA_LICENSE.md](../DATA_LICENSE.md)).

Prior to splitting, `scripts/prepare_data.py` executes two deterministic integrity checks (`seed = 42`):

1. **Exact deduplication (SHA-256):** Drops byte-identical image duplicates (such as the known duplicate `patches_105.jpg` in NEU-DET distributions) and logs every removed ID in `manifest.json`.
2. **Perceptual grouping (64-bit dHash):** Groups images sharing an identical difference hash so visually identical surface crops can never span `train`, `val`, and `test`.
3. **Stratified 70 / 15 / 15 split:** Splits class clusters deterministically by primary defect class and enforces `verify_no_leakage()` across sample IDs, SHA-256 digests, and dHash clusters.

## 2. Controlled comparisons and ablations

All models are evaluated on the **exact same held-out test split** from `manifest.json`:

1. **PyTorch CNN Baseline (*Study / Research Exploration*):** Compact 4-block Conv-BN-ReLU-MaxPool network (`DefectCNN`) trained from scratch on image-level primary defect labels (`128×128`, AdamW, cosine schedule, best validation macro-F1 checkpoint). Evaluates what can be achieved without bounding-box localization or pretrained backbones.
2. **Ultralytics YOLO Detector:** Fine-tuned `yolo11n` on bounding-box labels (`320×320`, `seed = 42`, `deterministic = True`), providing both defect localization (`mAP@0.5`, `mAP@0.5:0.95`) and per-class precision/recall.
3. **OpenCV Preprocessing Ablation (`raw` vs. `clahe`):** Both the PyTorch CNN and YOLO are compared with unmodified grayscale inputs (`raw`) versus local Contrast-Limited Adaptive Histogram Equalization (`clahe`, `clipLimit = 2.0`, `tileGridSize = 8×8`), isolating whether contrast normalization helps low-contrast classes (`crazing`, `rolled-in_scale`) without inflating false positives on specular steel textures.

## 3. Metrics, latency, and error analysis

- **Classification (CNN baseline):** Accuracy, macro-F1, per-class precision/recall/F1, and 6×6 confusion matrix.
- **Detection (YOLO):** `mAP@0.5`, `mAP@0.5:0.95`, per-class `AP@0.5`, precision, recall, and localized false-positive / false-negative extraction (`extract_error_cases`).
- **Latency:** Sequential wall-clock inference measured after 5 warm-up passes over 50 timed forward passes (`p50_ms`, `p95_ms`, `fps`), recording device type (`cpu` vs. `cuda`).
- **Honesty policy:** No benchmark numbers are fabricated or copied from external papers. Any table entry not yet executed on downloaded NEU-DET data remains explicitly marked `[TBD after running eval]`.
