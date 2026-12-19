"""Evaluate detected grain counts against manual reference counts.

Manifest CSV columns: image_path,reference_count; optional condition column.
Paths may be absolute or relative to the manifest file.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from grain_pipeline import analyze_rgb, audit_capture, requires_review


def metrics(rows):
    valid = [row for row in rows if row.get("absolute_error") is not None]
    if not valid:
        return {"images": 0}
    errors = np.array([row["absolute_error"] for row in valid], dtype=float)
    signed = np.array([row["signed_error"] for row in valid], dtype=float)
    accepted = [row for row in valid if not row["review_flag"]]
    return {
        "images": len(valid),
        "mae_kernels_per_image": float(np.mean(errors)),
        "median_absolute_error": float(np.median(errors)),
        "mean_signed_error_detected_minus_reference": float(np.mean(signed)),
        "exact_count_rate": float(np.mean(errors == 0)),
        "review_rate": float(np.mean([row["review_flag"] for row in valid])),
        "automatic_coverage": float(len(accepted) / len(valid)),
        "accepted_image_mae": float(np.mean([row["absolute_error"] for row in accepted])) if accepted else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the grain-counting heuristic on manually counted images.")
    parser.add_argument("manifest", help="CSV with image_path,reference_count and optional condition columns")
    parser.add_argument("--output", default="count_evaluation.csv", help="Per-image output CSV")
    parser.add_argument("--summary", default="count_evaluation_summary.json", help="Aggregate metrics JSON")
    parser.add_argument("--invert-mask", action="store_true", help="Invert the foreground segmentation mask")
    parser.add_argument("--audit", action="store_true", help="Include the same perturbation stability gate as the app (slower)")
    args = parser.parse_args()

    manifest = Path(args.manifest).expanduser().resolve()
    output_rows = []
    with manifest.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        required = {"image_path", "reference_count"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise SystemExit("Manifest must include image_path and reference_count columns.")
        for line_number, item in enumerate(reader, start=2):
            path = Path(item["image_path"].strip()).expanduser()
            if not path.is_absolute():
                path = manifest.parent / path
            row = {"image_path": str(path), "condition": item.get("condition", "")}
            try:
                reference_count = int(item["reference_count"])
                if reference_count < 0:
                    raise ValueError("reference_count cannot be negative")
                with Image.open(path) as image:
                    result = analyze_rgb(np.asarray(image.convert("RGB")), args.invert_mask)
                audit = audit_capture(result, args.invert_mask) if args.audit else None
                reasons = list(result["quality"]["flags"])
                if audit and audit["needs_review"]:
                    reasons.append("Count is unstable under controlled image changes.")
                row.update({
                    "reference_count": reference_count,
                    "detected_count": result["count"],
                    "signed_error": result["count"] - reference_count,
                    "absolute_error": abs(result["count"] - reference_count),
                    "quality_score": result["quality"]["score"],
                    "review_flag": requires_review(result, audit),
                    "review_reasons": " | ".join(reasons),
                    "unstable_variant_fraction": audit["unstable_fraction"] if audit else "",
                    "error": "",
                })
            except Exception as exc:
                row.update({"reference_count": item.get("reference_count", ""), "detected_count": "",
                            "signed_error": "", "absolute_error": None, "quality_score": "",
                            "review_flag": "", "review_reasons": "", "unstable_variant_fraction": "",
                            "error": f"CSV row {line_number}: {exc}"})
            output_rows.append(row)

    fieldnames = ["image_path", "condition", "reference_count", "detected_count", "signed_error",
                  "absolute_error", "quality_score", "review_flag", "review_reasons", "unstable_variant_fraction", "error"]
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    groups = {}
    conditions = sorted({row["condition"] for row in output_rows if row["condition"]})
    for condition in conditions:
        groups[condition] = metrics([r for r in output_rows if r["condition"] == condition])
    summary = {
        "overall": metrics(output_rows),
        "by_condition": groups,
        "failed_rows": sum(bool(row.get("error")) for row in output_rows),
        "stability_audit_enabled": args.audit,
        "method": "Current classical segmentation pipeline plus rule-based input-quality review gate",
        "limitations": "Metrics evaluate counts only. Quality flags are heuristic and must be calibrated on development data. Report the gate's coverage and accepted-image error together; do not treat it as a certified grader.",
    }
    summary_path = Path(args.summary).expanduser().resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Per-image results: {output_path}\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
