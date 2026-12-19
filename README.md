# Grain Quality Screening Prototype

A Streamlit research prototype for visual screening of grain images. It estimates grain-like regions using classical computer vision and flags capture conditions or unstable counts for human review.

## Research question

Does an interpretable quality and stability gate reduce count error on accepted images, and what proportion of images must be reviewed? The proposed contribution is the combined workflow and its evaluation on held-out capture conditions. Its novelty and effectiveness remain to be established through literature comparison and experiments.

## Features

- Segmentation, estimated region counts and shape measurements, and exploratory discoloration masks.
- Capture checks for brightness, contrast, blur, clipping, foreground coverage and small regions.
- Optional robustness audit: rerun segmentation on controlled lighting, blur, contrast and resolution variants; flag large count changes.
- Downloadable JSON reports and optional n8n metadata delivery.
- Evaluation against manually checked counts, with per-condition error and review coverage.

## Run on Windows PowerShell

From the project directory, activate your existing environment, or create one:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On macOS/Linux use `python3 -m venv .venv`, `source .venv/bin/activate`, then install and run the same way. Upload one image with clear grain/background contrast. The robustness audit takes longer because it repeats the analysis.

## Evaluate

Create a CSV with manually checked whole-image counts, for example:

```csv
image_path,reference_count,condition
images/sample_001.jpg,42,bright_white_background
images/sample_002.jpg,38,dim_phone_camera
```

Paths may be absolute or relative to the CSV. Run:

```powershell
python evaluate_counts.py annotations.csv --output results/per_image.csv --summary results/summary.json
```

Add `--audit` to evaluate the same quality and stability gate used by the default app settings. This repeats segmentation for each image and takes longer. Use `--invert-mask` only when the foreground polarity is consistently reversed.

Use separate development and held-out images. Keep images from the same capture or burst in the same split. Compare error on all images against error on accepted images and report coverage alongside it. Evaluate real capture conditions as well as synthetic perturbations. Run with and without `--audit` to compare the two gates. Inspect `failed_rows` and per-image errors before interpreting the summary.

## Limitations

Thresholds are heuristic starting points, not calibrated probabilities. Stability is not accuracy. Region counts are not validated kernel counts. Candidate color masks cannot diagnose mold or disease. This prototype does not certify USDA grades, measure internal properties, or accept or reject commercial batches. Federated learning and video are not implemented. Large datasets and environments are excluded from version control.

## Optional n8n integration

Enter a POST webhook URL in the sidebar to send the JSON report after analysis. The image is not sent. Leave the field blank to disable delivery. Keep the URL private.

## Files

- `app.py`: Streamlit interface and report export.
- `grain_pipeline.py`: shared image analysis.
- `image_processing.py`: enhancement, segmentation and feature extraction.
- `quality_assurance.py`: quality checks and perturbation audit.
- `evaluate_counts.py`: reference-count evaluation.
- `grading_automation.py`: optional webhook delivery.
