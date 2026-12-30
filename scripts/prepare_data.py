"""Prepare leakage-free stratified NEU-DET splits for raw and CLAHE ablations."""

import argparse
from pathlib import Path

from defect_vision.config import load_config
from defect_vision.dataset import build_splits, discover_neu_det, export_prepared_dataset


def prepare(
    data_dir: Path,
    output_dir: Path,
    config_path: str = "configs/experiment.toml",
    ablations: tuple[str, ...] = ("raw", "clahe"),
) -> dict[str, int]:
    cfg = load_config(config_path)
    samples = discover_neu_det(data_dir)
    splits, removed = build_splits(samples, cfg)
    for ablation in ablations:
        export_prepared_dataset(splits, removed, output_dir, cfg, ablation=ablation)  # type: ignore[arg-type]
    counts = {name: len(items) for name, items in splits.items()}
    print(f"Prepared {counts} (removed {len(removed)} exact duplicates) -> {output_dir}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build leakage-free NEU-DET splits.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/NEU-DET"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    parser.add_argument("--config", default="configs/experiment.toml")
    args = parser.parse_args()
    prepare(args.data_dir, args.output, args.config)
