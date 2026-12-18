# Smart Shipping Container Inspection (DL Project)

## Folder Structure
- `app.py` — Streamlit web app (supports **both images and videos**, ISO 6346 ID analysis, and structured report downloads)
- `docs/` — project plans and first review documentation (`plan.md`, `working_plan.md`, `first_review.md`)
- `data/raw/` — original downloaded datasets and zip archives
- `data/processed/` — clean, deduplicated YOLO dataset (`train`, `valid`, `test`, `data.yaml`)
- `models/` — pretrained `yolo11n.pt` and trained `best.pt`
- `src/` — Python modules:
  - `prepare_data.py` — deduplicate & split raw datasets
  - `train.py` — train YOLO11n and evaluate on `val` and `test`
  - `detect.py` — CLI damage detection test script
  - `view_results.py` — view training curves and confusion matrix
  - `ocr_id.py` — ISO 6346 ID reader & check-digit validator
  - `inspect_core.py` — unified image + video analysis engine
  - `report_pdf.py` — structured Markdown & ReportLab PDF generator
- `runs/` — YOLO training logs, metrics, and evaluation plots
- `outputs/` — annotated prediction images & inspection reports (`report.json`, evidence frames)

## Quick Commands
```bash
# Install UI & PDF packages (if not installed yet)
pip install streamlit reportlab

# Launch the Streamlit web app
streamlit run app.py

# Or run individual scripts from CLI
python3 src/view_results.py
python3 src/detect.py --show
python3 src/ocr_id.py path/to/photo.jpg
python3 src/train.py
```
