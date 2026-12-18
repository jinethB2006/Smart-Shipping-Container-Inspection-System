"""Neat Streamlit UI for Smart Shipping Container Inspection (Images & Videos)."""

import json
from pathlib import Path
import sys
import tempfile
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inspect_core import find_default_weights, inspect_images, inspect_video  # noqa: E402
from report_pdf import generate_pdf_bytes, report_to_markdown  # noqa: E402

SIDE_OPTIONS = ["Unspecified", "Doors End", "Front End", "Left Side", "Right Side"]


def list_available_weights() -> list[Path]:
    weights = []
    for name in ["best_yolo11s.pt", "best_yolo11n.pt", "best.pt"]:
        p = BASE_DIR / "models" / name
        if p.exists():
            weights.append(p)
    for p in sorted(BASE_DIR.glob("runs/*/weights/best.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
        if p not in weights:
            weights.append(p)
    return weights


def render_report(report: dict) -> None:
    meta = report["metadata"]
    c = report["container"]
    cov = report["coverage"]
    s = report["summary"]

    st.divider()
    st.subheader("Inspection Results")

    # Top KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Container ID", c["id"] or "UNREADABLE", c["status"])
    col2.metric("Total Defects", s["total_findings"])
    col3.metric("Overall Severity", s["overall_severity"], "Review Needed" if s["requires_human_review"] else "Automated Est.")
    col4.metric("Size / Type", c["size_type_code"])

    # ISO 6346 Details & Side Coverage
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("#### ISO 6346 Container Details")
        st.table([
            {"Field": "Container Number", "Value": c["id"] or f"UNREADABLE (raw: {c['best_raw'] or 'none'})"},
            {"Field": "Check Digit Valid", "Value": "Yes" if c["check_digit_passed"] else "No"},
            {"Field": "Owner Code", "Value": f"{c['owner_code']} — {c['owner_name']}"},
            {"Field": "Equipment Category", "Value": f"{c['category_code']} ({c['category_desc']})"},
            {"Field": "Serial / Check Digit", "Value": f"{c['serial_number']} / {c['check_digit']}"},
            {"Field": "Size / Type", "Value": f"{c['size_type_code']} ({c['size_type_desc']})"},
            {"Field": "OCR Engine", "Value": c["backend"]},
        ])

    with right_col:
        st.markdown("#### Coverage & Defect Counts")
        counts = s["counts_by_class"]
        st.table([
            {"Metric": "Inspected Sides", "Details": ", ".join(cov["inspected_sides"])},
            {"Metric": "Not Inspected Sides", "Details": ", ".join(cov["not_inspected_sides"])},
            {"Metric": "Dent Count", "Details": str(counts["dent"])},
            {"Metric": "Hole Count", "Details": str(counts["hole"])},
            {"Metric": "Rust Count", "Details": str(counts["rust"])},
            {"Metric": "Model / Threshold", "Details": f"{meta['model_weights']} (conf >= {meta['conf_threshold']})"},
        ])
        if meta["input_type"] == "video":
            st.caption(
                f"Video: {meta.get('duration_sec', 0)}s | Sampled {meta.get('frames_sampled', 0)} frames "
                f"(kept {meta.get('frames_kept', 0)} sharp frames, detections deduplicated across frames)."
            )

    # Detailed Findings Table
    st.markdown("#### Detailed Damage Findings")
    if not report["findings"]:
        st.success("No surface defects detected above the selected confidence threshold.")
    else:
        st.dataframe(
            [
                {
                    "ID": f["finding_id"],
                    "Class": f["class_name"],
                    "Side": f["side"],
                    "Source": f["source"],
                    "Confidence": f["confidence"],
                    "Area %": f["area_percent"],
                    "Severity": f["severity_label"],
                }
                for f in report["findings"]
            ],
            width="stretch",
            hide_index=True,
        )

    # Annotated Evidence Images
    st.markdown("#### Annotated Evidence")
    ev_list = report["evidence_images"]
    cols = st.columns(min(3, max(1, len(ev_list))))
    for i, ev in enumerate(ev_list):
        img_path = Path(ev["path"])
        if img_path.exists():
            cols[i % len(cols)].image(str(img_path), caption=f"{ev['label']} ({ev['detections']} detections)", width="stretch")

    # Limitations
    with st.expander("Limitations & Disclaimer", expanded=False):
        for lim in report["limitations"]:
            st.write(f"- {lim}")

    # Downloads
    st.markdown("#### Download Structured Report")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download JSON Report",
        data=json.dumps(report, indent=2),
        file_name=f"{meta['inspection_id']}.json",
        mime="application/json",
        width="stretch",
    )
    d2.download_button(
        "Download Markdown Report",
        data=report_to_markdown(report),
        file_name=f"{meta['inspection_id']}.md",
        mime="text/markdown",
        width="stretch",
    )
    try:
        pdf_bytes = generate_pdf_bytes(report)
        d3.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=f"{meta['inspection_id']}.pdf",
            mime="application/pdf",
            width="stretch",
        )
    except ImportError:
        d3.info("Install `reportlab` (`pip install reportlab`) to enable PDF export.")


def main():
    st.set_page_config(page_title="Container Inspection System", layout="wide")
    st.title("Smart Shipping Container Inspection")
    st.caption("Upload container photo(s) or a video to detect damage (dent, hole, rust), validate the ISO 6346 ID, and generate a structured report.")

    # Sidebar settings
    st.sidebar.header("Settings")
    available_weights = list_available_weights()
    if available_weights:
        selected_weight = st.sidebar.selectbox(
            "Model Weights",
            options=available_weights,
            format_func=lambda p: str(p.relative_to(BASE_DIR)),
        )
    else:
        selected_weight = None
        st.sidebar.error("No trained model found. Run `python3 src/train.py` first.")

    conf_thresh = st.sidebar.slider("Confidence Threshold", min_value=0.10, max_value=0.80, value=0.25, step=0.05)
    sample_fps = st.sidebar.slider("Video Sampling Rate (FPS)", min_value=0.5, max_value=3.0, value=1.5, step=0.5)
    use_tiling = st.sidebar.checkbox("2x2 Tiled Scan (Small Defects, Slower)", value=False)

    # Input mode
    mode = st.radio("Select Input Type", ["Upload Image(s)", "Upload Video"], horizontal=True)

    if mode == "Upload Image(s)":
        uploaded_imgs = st.file_uploader(
            "Upload 1 or more container images",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            accept_multiple_files=True,
        )
        side_tags = []
        if uploaded_imgs:
            st.markdown("**Tag container side for each image (optional):**")
            tag_cols = st.columns(min(3, len(uploaded_imgs)))
            for idx, uf in enumerate(uploaded_imgs):
                tag = tag_cols[idx % len(tag_cols)].selectbox(
                    f"Side: {uf.name}",
                    SIDE_OPTIONS,
                    key=f"side_{idx}_{uf.name}",
                )
                side_tags.append(tag)

        c1, c2 = st.columns([1, 1])
        analyze_clicked = c1.button("Analyze Images", type="primary", disabled=not (uploaded_imgs and selected_weight), width="stretch")
        demo_clicked = c2.button("Run Quick Sample Demo", disabled=selected_weight is None, width="stretch")

        if analyze_clicked and uploaded_imgs:
            with st.spinner("Running damage detection and ISO 6346 OCR..."):
                with tempfile.TemporaryDirectory() as tmpdir:
                    paths = []
                    for uf in uploaded_imgs:
                        p = Path(tmpdir) / uf.name
                        p.write_bytes(uf.getbuffer())
                        paths.append(p)
                    st.session_state["report"] = inspect_images(
                        paths, sides=side_tags, weights_path=selected_weight, conf_thresh=conf_thresh, use_tiling=use_tiling
                    )

        if demo_clicked:
            test_dir = BASE_DIR / "data" / "processed" / "test" / "images"
            sample_imgs = sorted(test_dir.glob("*"))[:2]
            if not sample_imgs:
                st.error("No sample test images found in data/processed/test/images/.")
            else:
                with st.spinner("Running sample inspection..."):
                    st.session_state["report"] = inspect_images(
                        sample_imgs,
                        sides=["Left Side", "Doors End"][: len(sample_imgs)],
                        weights_path=selected_weight or find_default_weights(),
                        conf_thresh=conf_thresh,
                        use_tiling=use_tiling,
                    )

    else:
        uploaded_vid = st.file_uploader("Upload a container inspection video", type=["mp4", "avi", "mov", "mkv"])
        vid_side = st.selectbox("Visible side in video (optional)", SIDE_OPTIONS)
        if st.button("Analyze Video", type="primary", disabled=not (uploaded_vid and selected_weight)):
            with st.spinner("Sampling video frames, running YOLO + OCR, and deduplicating detections..."):
                with tempfile.TemporaryDirectory() as tmpdir:
                    vpath = Path(tmpdir) / uploaded_vid.name
                    vpath.write_bytes(uploaded_vid.getbuffer())
                    st.session_state["report"] = inspect_video(
                        vpath,
                        side_label=vid_side,
                        weights_path=selected_weight,
                        conf_thresh=conf_thresh,
                        sample_fps=sample_fps,
                        use_tiling=use_tiling,
                    )

    if "report" in st.session_state:
        render_report(st.session_state["report"])


if __name__ == "__main__":
    main()
