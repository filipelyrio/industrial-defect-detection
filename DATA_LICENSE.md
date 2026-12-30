# Data provenance and licensing

This repository contains **no proprietary or confidential data** and **does not redistribute raw dataset images**.

## NEU Surface Defect Database (NEU-DET)

- **Origin:** Northeastern University (NEU), China — K. Song and Y. Yan, *"A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects,"* Applied Surface Science, vol. 285, pp. 858–864, 2013.
- **Contents:** 1,800 grayscale images (200×200 px) across six hot-rolled steel surface defect categories (300 images per class: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`) with Pascal VOC XML bounding-box annotations.
- **Terms of use:** Provided by the authors for non-commercial academic research. Do not commit downloaded images or extracted splits to version control (the `data/` and `runs/` directories are ignored via `.gitignore`).
- **Official source:** <https://faculty.neu.edu.cn/songkc/en/zdylm/263265/>
- **Alternative mirror (requires Kaggle account):** `kaggle datasets download -d kaustubhdikshit/neu-surface-defect-database`

## Pretrained detection weights

- **Ultralytics YOLO (`yolo11n.pt`):** Downloaded on demand by the Ultralytics runtime under the AGPL-3.0 license for open-source research and evaluation.
