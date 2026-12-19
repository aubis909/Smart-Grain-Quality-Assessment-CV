"""Heuristic acquisition-quality and prediction-stability checks for grain images.

These checks are decision-support signals, not calibrated probabilities or a
replacement for expert grading. Thresholds must be validated on local images.
"""

import cv2
import numpy as np


def assess_image_quality(image_bgr, foreground_mask=None, labels=None):
    """Return transparent image/segmentation diagnostics and a review decision."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    clipped_fraction = float(np.mean((gray <= 3) | (gray >= 252)))

    flags = []
    deductions = 0
    if brightness < 35 or brightness > 225:
        flags.append("Image is very dark or overexposed.")
        deductions += 25
    if contrast < 18:
        flags.append("Image contrast is low; grain boundaries may be hard to segment.")
        deductions += 20
    if blur_score < 35:
        flags.append("Image may be blurred or out of focus.")
        deductions += 25
    if clipped_fraction > 0.12:
        flags.append("A large fraction of pixels are nearly black or saturated white.")
        deductions += 15

    foreground_fraction = None
    border_fraction = None
    component_count = None
    tiny_component_fraction = None
    if foreground_mask is not None:
        fg = foreground_mask > 0
        foreground_fraction = float(np.mean(fg))
        if foreground_fraction < 0.01 or foreground_fraction > 0.85:
            flags.append("Foreground coverage is implausibly small or large; check mask polarity/background.")
            deductions += 30
        elif foreground_fraction > 0.65:
            flags.append("Grains occupy most of the frame; overlap or cropping may affect the count.")
            deductions += 10

        edge = np.zeros_like(fg, dtype=bool)
        edge[:2, :] = edge[-2:, :] = True
        edge[:, :2] = edge[:, -2:] = True
        border_fraction = float(np.count_nonzero(fg & edge) / max(np.count_nonzero(fg), 1))
        if border_fraction > 0.08:
            flags.append("Foreground touches the image boundary; some grains may be cropped.")
            deductions += 15

    if labels is not None:
        ids, counts = np.unique(labels, return_counts=True)
        areas = counts[ids != 0]
        component_count = int(len(areas))
        if component_count == 0:
            flags.append("No grain-like components were segmented.")
            deductions += 40
        else:
            median_area = float(np.median(areas))
            tiny_component_fraction = float(np.mean(areas < max(20.0, median_area * 0.2)))
            if tiny_component_fraction > 0.25:
                flags.append("Many segmented regions are very small; noise or over-segmentation is possible.")
                deductions += 15

    score = max(0, 100 - deductions)
    status = "REVIEW / RETAKE" if flags else "SCREENING INPUT PASSED"
    return {
        "score": int(score),
        "status": status,
        "flags": flags,
        "brightness_mean": brightness,
        "contrast_std": contrast,
        "laplacian_variance": blur_score,
        "clipped_pixel_fraction": clipped_fraction,
        "foreground_fraction": foreground_fraction,
        "foreground_border_fraction": border_fraction,
        "component_count": component_count,
        "tiny_component_fraction": tiny_component_fraction,
    }


def make_stress_variants(image_bgr):
    """Create deterministic capture-degradation variants for sensitivity audit."""
    image = image_bgr
    def adjust(alpha, beta):
        return np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    darker = adjust(0.8, -25)
    brighter = adjust(1.0, 35)
    blurred = cv2.GaussianBlur(image, (9, 9), 2.0)
    low_contrast = adjust(0.65, 35)
    small = cv2.resize(image, (max(32, image.shape[1] // 2), max(32, image.shape[0] // 2)))
    small = cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return {
        "Darker capture": darker,
        "Brighter capture": brighter,
        "Blurred capture": blurred,
        "Low contrast": low_contrast,
        "Reduced resolution": small,
    }


def summarize_stability(reference_count, variant_counts, max_relative_drift=0.20):
    """Summarize count sensitivity; this is not accuracy without ground truth."""
    denominator = max(int(reference_count), 1)
    results = []
    for name, count in variant_counts.items():
        drift = abs(int(count) - int(reference_count)) / denominator
        results.append({"variant": name, "count": int(count), "relative_count_drift": drift,
                        "unstable": drift > max_relative_drift})
    unstable = [item for item in results if item["unstable"]]
    return {
        "results": results,
        "max_relative_drift": float(max_relative_drift),
        "unstable_fraction": len(unstable) / max(len(results), 1),
        "needs_review": bool(unstable),
        "note": "Sensitivity to controlled image changes; not a measure of detection accuracy.",
    }
