"""Export a concise Markdown error-analysis worksheet from evaluation error records."""

import argparse
import json
from collections import Counter
from pathlib import Path


def build_report(error_file: Path, output_file: Path, top_k: int = 10) -> None:
    payload = json.loads(error_file.read_text(encoding="utf-8"))
    lines = ["# Automated Error Analysis Summary", ""]
    for ablation, models in payload.items():
        lines.append(f"## Preprocessing: `{ablation}`")
        lines.append("")
        if "baseline_cnn" in models:
            cnn_errs = models["baseline_cnn"]
            pairs = Counter((e["true_class"], e["predicted_class"]) for e in cnn_errs)
            lines.append(f"### PyTorch CNN Baseline ({len(cnn_errs)} misclassifications)")
            lines.append("")
            for (truth, pred), count in pairs.most_common(top_k):
                lines.append(f"- `{truth}` → `{pred}`: {count}")
            lines.append("")
        if "yolo" in models:
            fps = models["yolo"].get("false_positives", [])
            fns = models["yolo"].get("false_negatives", [])
            lines.append(
                f"### YOLO Detector ({len(fps)} false positives, {len(fns)} false negatives)"
            )
            lines.append("")
            confusions = Counter(
                (fp["confused_with"], fp["predicted_class"])
                for fp in fps
                if fp.get("confused_with")
            )
            if confusions:
                lines.append("Top localized class confusions:")
                for (truth, pred), count in confusions.most_common(top_k):
                    lines.append(f"- `{truth}` predicted as `{pred}`: {count}")
                lines.append("")
            fn_counts = Counter(fn["true_class"] for fn in fns)
            if fn_counts:
                lines.append("Missed detections by ground-truth class:")
                for cls_name, count in fn_counts.most_common():
                    lines.append(f"- `{cls_name}`: {count}")
                lines.append("")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize FP/FN errors into Markdown.")
    parser.add_argument("--input", type=Path, default=Path("runs/neu_det/error_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/neu_det/error_summary.md"))
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    build_report(args.input, args.output, top_k=args.top_k)
