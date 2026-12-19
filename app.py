import json
import uuid

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from grading_automation import AutomationManager
from grain_pipeline import analyze_rgb, audit_capture, requires_review


st.set_page_config(page_title="Grain Quality Screening Research Prototype", layout="wide")
st.title("🌾 Grain Quality Screening Prototype")
st.caption("Image-based screening with input-quality checks and sensitivity auditing")
st.warning(
    "Research prototype only. The discoloration indicators and segmentation count are heuristic; "
    "they are not a certified grade, disease diagnosis, or validated measure of grain damage. "
    "Do not use them alone to accept or reject a commercial batch."
)

st.sidebar.markdown("### Segmentation")
invert_bg = st.sidebar.checkbox(
    "Invert foreground mask", value=False,
    help="Use only if the binary preview marks the background as foreground.",
)
run_audit = st.sidebar.checkbox(
    "Run capture robustness audit", value=True,
    help="Reprocess controlled brightness, blur, contrast, and resolution variants to measure count sensitivity.",
)
st.sidebar.markdown("### Optional workflow integration")
n8n_webhook = st.sidebar.text_input(
    "n8n Webhook URL", value="", placeholder="https://your-n8n-domain.com/webhook/..."
)

uploaded_file = st.file_uploader("Upload a sample image", type=["jpg", "jpeg", "png", "bmp", "webp"])


if uploaded_file:
    try:
        pil_image = Image.open(uploaded_file).convert("RGB")
        rgb = np.asarray(pil_image)
        st.image(rgb, caption=f"Input preview — {uploaded_file.name}", use_container_width=True)
        st.caption("Analysis preserves aspect ratio and limits the longest side to 960 pixels.")
        if st.button("Analyze sample", type="primary"):
            with st.spinner("Checking image quality and processing the sample…"):
                result = analyze_rgb(rgb, invert_bg)

                audit = None
                if run_audit:
                    audit = audit_capture(result, invert_bg)

                record_id = str(uuid.uuid4())[:8]
                review = requires_review(result, audit)
                decision = "REVIEW / RETAKE RECOMMENDED" if review else "INPUT CHECKS PASSED — MANUAL REVIEW STILL REQUIRED"

            if review:
                st.error(decision)
            else:
                st.success(decision)
            st.markdown("### Reliability checks")
            q = result["quality"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Input quality heuristic", f"{q['score']}/100")
            c2.metric("Segmented regions", result["count"])
            c3.metric("Candidate discoloration pixels", f"{result['candidate_share']:.2f}%")
            c4.metric("Review status", "Review" if review else "Passed checks")
            st.caption("The quality score is an interpretable rule-based screening signal, not a calibrated probability.")

            if q["flags"]:
                st.markdown("**Reasons for review**")
                for flag in q["flags"]:
                    st.write(f"- {flag}")
            else:
                st.info("No configured capture-quality warning was triggered. This does not establish that segmentation or defect estimates are correct.")

            with st.expander("Image-quality measurements", expanded=False):
                st.json({k: v for k, v in q.items() if k not in ("flags", "status")})

            if audit:
                st.markdown("### Capture robustness audit")
                st.write(audit["note"])
                st.dataframe(audit["results"], use_container_width=True, hide_index=True)
                st.metric("Perturbation variants with >20% count drift", f"{audit['unstable_fraction'] * 100:.0f}%")
                st.caption("This is a sensitivity experiment, not accuracy: no ground-truth kernel counts are available here.")

            st.markdown("### Screening measurements (heuristic; not a grade)")
            m1, m2, m3 = st.columns(3)
            m1.metric("Mean segmented area", f"{result['mean_area']:.1f} px²")
            m2.metric("Mean equivalent diameter", f"{result['mean_diameter']:.1f} px")
            m3.metric("Foreground coverage", f"{np.mean(result['mask'] > 0) * 100:.1f}%")
            st.caption(
                "Color masks identify candidate pixels only. Lighting, variety, surface texture, and camera settings "
                "can cause false positives; no mold, chalkiness, USDA grade, or commercial damage percentage is inferred."
            )

            st.markdown("### Visual diagnostics")
            p1, p2, p3 = st.columns(3)
            p1.image(result["bgr"], channels="BGR", caption="Analysis image", use_container_width=True)
            p2.image(result["masked"], channels="BGR", caption="Candidate discoloration mask", use_container_width=True)
            p3.image(result["skeleton"], caption="Skeletonized foreground", use_container_width=True)
            with st.expander("Processing stages"):
                for key, title in [("grayscale", "Grayscale"), ("gamma_corr", "Gamma correction"),
                                   ("stretched", "Contrast stretching"), ("median", "Median filtering"),
                                   ("laplacian", "Laplacian response"), ("otsu_mask", "Foreground mask")]:
                    st.image(result["intermediates"][key], caption=title, use_container_width=True)
                distance = cv2.normalize(result["distance"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                st.image(distance, caption="Distance transform", use_container_width=True)

            report = {
                "sample_id": record_id,
                "filename": uploaded_file.name,
                "analysis_resolution": [int(result["rgb"].shape[1]), int(result["rgb"].shape[0])],
                "screening_decision": decision,
                "quality_checks": q,
                "segmented_region_count": result["count"],
                "candidate_discoloration_pixel_share_percent": round(result["candidate_share"], 4),
                "robustness_audit": audit,
                "limitations": "Heuristic screening only; requires independent ground-truth validation.",
            }
            st.download_button("Download analysis report (JSON)", json.dumps(report, indent=2),
                               file_name=f"grain_screening_{record_id}.json", mime="application/json")

            if n8n_webhook.strip():
                ok, message = AutomationManager(n8n_webhook.strip()).send_payload(report)
                if ok:
                    st.success("Summary sent to the configured n8n webhook. The image itself was not sent.")
                else:
                    st.error(f"Webhook delivery failed: {message}")
    except Exception as exc:
        st.error(f"Could not analyze this image: {exc}")
else:
    st.info("Upload a clear image of grains on a contrasting background. The app will flag capture conditions and show how sensitive the segmentation count is to controlled image changes.")
