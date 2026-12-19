"""Reusable heuristic image pipeline shared by the UI and research evaluator."""

import cv2
import numpy as np

from image_processing import ImageProcessor
from quality_assurance import assess_image_quality, make_stress_variants, summarize_stability


def analyze_rgb(rgb_image, invert_mask=False):
    """Analyze one RGB image and return screening measurements and diagnostics."""
    rgb = np.asarray(rgb_image)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected an 8-bit RGB image with three color channels.")
    height, width = rgb.shape[:2]
    if not height or not width:
        raise ValueError("Image is empty.")
    scale = min(1.0, 960 / max(height, width))
    if scale < 1:
        rgb = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    processor = ImageProcessor(target_size=(bgr.shape[1], bgr.shape[0]))
    intermediates, _, _, mask = processor.enhance_image(bgr, invert_mask=invert_mask)
    masked, candidate_mask = processor.generate_hsv_mask(bgr, mask)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    skeleton, distance, labels, props, corners = processor.perform_morphology(mask, gray)
    quality = assess_image_quality(bgr, mask, labels)
    foreground_area = max(np.count_nonzero(mask), 1)
    areas = [float(prop.area) for prop in props]
    return {
        "rgb": rgb, "bgr": bgr, "intermediates": intermediates, "mask": mask,
        "masked": masked, "candidate_mask": candidate_mask, "skeleton": skeleton,
        "distance": distance, "labels": labels, "props": props, "corners": corners,
        "quality": quality, "candidate_share": float(np.count_nonzero(candidate_mask) / foreground_area * 100),
        "count": len(props), "mean_area": float(np.mean(areas)) if areas else 0.0,
        "mean_diameter": float(np.mean([p.equivalent_diameter_area for p in props])) if props else 0.0,
    }


def audit_capture(result, invert_mask=False):
    """Apply the same deterministic perturbation audit in the UI and evaluator."""
    counts = {}
    for name, variant in make_stress_variants(result["bgr"]).items():
        counts[name] = analyze_rgb(cv2.cvtColor(variant, cv2.COLOR_BGR2RGB), invert_mask)["count"]
    return summarize_stability(result["count"], counts)


def requires_review(result, audit=None):
    return bool(result["quality"]["flags"] or (audit and audit["needs_review"]))
