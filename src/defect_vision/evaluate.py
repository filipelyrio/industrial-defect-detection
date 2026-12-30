"""Unified CLI runner for PyTorch CNN baseline and YOLO + OpenCV ablation experiments."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .baseline_cnn import train_and_evaluate_cnn
from .config import load_config
from .yolo_detector import train_and_evaluate_yolo


def run_evaluation(
    config_path: str,
    prepared_dir: Path,
    output_dir: Path,
    ablations: list[str],
    models: list[str],
) -> dict:
    cfg = load_config(config_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"config": asdict(cfg), "results": {}}
    all_errors: dict = {}

    for ablation in ablations:
        variant_dir = prepared_dir / ablation
        if not (variant_dir / "manifest.json").exists():
            raise FileNotFoundError(
                f"Prepared split not found at {variant_dir}. Run scripts/prepare_data.py first."
            )
        report["results"][ablation] = {}
        all_errors[ablation] = {}
        variant_out = output_dir / ablation

        if "baseline" in models:
            cnn_summary, cnn_errors = train_and_evaluate_cnn(variant_dir, variant_out, cfg)
            report["results"][ablation]["baseline_cnn"] = cnn_summary
            all_errors[ablation]["baseline_cnn"] = cnn_errors

        if "yolo" in models:
            yolo_summary, yolo_errors = train_and_evaluate_yolo(variant_dir, variant_out, cfg)
            report["results"][ablation]["yolo"] = yolo_summary
            all_errors[ablation]["yolo"] = yolo_errors

        (output_dir / "summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        (output_dir / "error_cases.json").write_text(
            json.dumps(all_errors, indent=2) + "\n", encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run controlled NEU-DET evaluation ablations.")
    parser.add_argument("--config", default="configs/experiment.toml")
    parser.add_argument("--prepared-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("runs/neu_det"))
    parser.add_argument(
        "--ablations", nargs="+", default=["raw", "clahe"], choices=["raw", "clahe"]
    )
    parser.add_argument(
        "--models", nargs="+", default=["baseline", "yolo"], choices=["baseline", "yolo"]
    )
    args = parser.parse_args()
    run_evaluation(args.config, args.prepared_dir, args.output, args.ablations, args.models)
