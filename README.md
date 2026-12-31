# Industrial Surface Defect Inspection Pipeline

[![Defect vision CI](https://github.com/filipelyrio/industrial-defect-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/filipelyrio/industrial-defect-detection/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/filipelyrio/industrial-defect-detection/blob/main/notebooks/colab_neu_det_eval.ipynb)

**Study / Research Exploration (PyTorch)** · Controlled computer vision evaluation on **NEU-DET** (hot-rolled steel surface defects)

This repository implements an end-to-end, leakage-checked industrial inspection pipeline comparing a **PyTorch CNN classification baseline** (*Study / Research Exploration*) against **Ultralytics YOLO object detection**, paired with a controlled **OpenCV CLAHE preprocessing ablation** and a **FastAPI inference service**.

[Experimental protocol](reports/protocol.md) · [Data provenance & license](DATA_LICENSE.md) · [Configuration](configs/experiment.toml) · [Study Notebook](notebooks/01_industrial_cv_walkthrough.ipynb) · [Colab GPU Notebook](notebooks/colab_neu_det_eval.ipynb)

---

## Run in 3 commands

Download the public **NEU-DET** archive into `data/NEU-DET/` (see [DATA_LICENSE.md](DATA_LICENSE.md) — raw dataset files are not redistributed here), then run:

```sh
make setup
make evaluate
make serve
```

- **No local GPU?** Launch [`notebooks/colab_neu_det_eval.ipynb`](https://colab.research.google.com/github/filipelyrio/industrial-defect-detection/blob/main/notebooks/colab_neu_det_eval.ipynb) on a free Google Colab T4 GPU to run all four controlled ablations (`raw` vs. `clahe` × PyTorch `DefectCNN` and `yolo11n`) and generate copy-paste-ready Markdown result tables.
- Run `make test` for offline lint (`ruff`), formatting checks, and synthetic-data unit tests (`pytest`) with no dataset download required.
- Open `http://127.0.0.1:8000/docs` after `make serve` to inspect `/health` and `/predict`.

---

## Pipeline architecture

```mermaid
flowchart TD
    D["NEU-DET Images + VOC XML"] --> H["SHA-256 Deduplication & 64-bit dHash Grouping"]
    H --> S["Stratified 70 / 15 / 15 Split (seed=42) + Leakage Assertion"]
    S --> R["Raw Grayscale"]
    S --> C["OpenCV CLAHE (clip=2.0, grid=8x8)"]
    R --> CNN["PyTorch DefectCNN Baseline (Study / Research Exploration)"]
    C --> CNN
    R --> YOLO["Ultralytics YOLO Detector"]
    C --> YOLO
    CNN --> E["Metrics, Confusion Matrix, FP/FN Error Dump & Latency"]
    YOLO --> E
    E --> API["FastAPI /predict & /health + Docker"]
```

---

## Controlled comparison & ablation table (NEU-DET)

All runs share the same frozen `seed = 42` test split after duplicate removal (`manifest.json`). No metrics are estimated or copied from external papers; cells below will be populated strictly from `runs/neu_det/summary.json` after executing `make evaluate` on downloaded NEU-DET data.

| Model | Preprocessing | Accuracy / Macro-F1 | mAP@0.5 | mAP@0.5:0.95 | CPU p50 / p95 (ms) | GPU p50 / p95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch `DefectCNN` *(Study / Research Exploration)* | `raw` | `[TBD after running eval]` | N/A *(image-level)* | N/A | `[TBD after running eval]` | `[TBD after running eval]` |
| PyTorch `DefectCNN` *(Study / Research Exploration)* | `clahe` | `[TBD after running eval]` | N/A *(image-level)* | N/A | `[TBD after running eval]` | `[TBD after running eval]` |
| Ultralytics `yolo11n` | `raw` | N/A *(box-level)* | `[TBD after running eval]` | `[TBD after running eval]` | `[TBD after running eval]` | `[TBD after running eval]` |
| Ultralytics `yolo11n` | `clahe` | N/A *(box-level)* | `[TBD after running eval]` | `[TBD after running eval]` | `[TBD after running eval]` | `[TBD after running eval]` |

### Per-class breakdown (6 NEU-DET defect categories)

| Class | Support (test boxes) | YOLO `raw` AP@0.5 | YOLO `clahe` AP@0.5 | Precision / Recall |
| :--- | :---: | :---: | :---: | :---: |
| `crazing` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `inclusion` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `patches` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `pitted_surface` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `rolled-in_scale` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `scratches` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

---

## Container & API usage

```sh
docker build -t defect-vision .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/runs:/app/runs:ro" defect-vision
```

```sh
curl -s http://127.0.0.1:8000/health
curl -s -X POST "http://127.0.0.1:8000/predict?preprocessing=clahe" -F "file=@sample.png"
```

---

## Error Analysis & Next Experiments

After running `make evaluate`, generate the structured error audit with:

```sh
.venv/bin/python scripts/error_analysis.py --input runs/neu_det/error_cases.json --output runs/neu_det/error_summary.md
```

### Expected failure modes under investigation
1. **Inter-class visual similarity:** Fine-grained texture overlap among `crazing`, `rolled-in_scale`, and `pitted_surface` under varying strip illumination (captured explicitly via localized class confusion counts in `extract_error_cases`).
2. **Preprocessing trade-off (`raw` vs. `clahe`):** CLAHE enhances low-contrast micro-cracks (`crazing`), but may amplify background mill grain and increase false positives on clean metal regions.
3. **Image-level CNN vs. localized detector:** Multi-defect images where a single-label CNN can only predict the majority defect class, whereas YOLO separates co-occurring defect boxes.

### Planned follow-up experiments
1. Repeat the frozen split evaluation across three seeds (`42`, `123`, `2026`) to report mean ± standard deviation instead of a single split estimate.
2. Add confidence-threshold calibration (precision-recall trade-off curves at fixed industrial recall targets such as ≥95% defect capture).
3. Compare `yolo11n` against `yolo11s` and benchmark ONNX Runtime CPU export for edge line-rate deployment constraints.
