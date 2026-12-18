# Smart Shipping Container Inspection System (Simple Image-Based Plan)

**Base Idea:** [plan.md](file:///home/saran/Work/DL%20Project/plan.md)  
**Input:** Container photos (1 or more images)  
**Goal:** A beginner-friendly Deep Learning project that detects container damage, reads the container ID, and creates a clean PDF report through a simple web app.

---

## 1. What the System Does (3 Simple Steps)

```text
Container Photo(s)
       |
       +--> [1] YOLO Damage Detector ----> Finds: dent, rust, hole, scratch
       |
       +--> [2] PaddleOCR + Check Digit -> Reads ID (e.g. CSQU3054383) & validates it
       |
       v
[3] Simple Severity Rule + ReportLab PDF + Streamlit Web App
```

### What We Simplified (To Keep It Beginner-Friendly)
- **Images instead of video:** No frame sampling, no blur filters, no object tracking, and no camera motion math. If you inspect 2 sides, just upload 2 photos.
- **One trained DL model:** Only train **one** YOLO model for damage detection. Use **PaddleOCR** as a ready-made pretrained OCR tool.
- **Simple UI & output:** One Python pipeline, one `app.py` Streamlit file, and one PDF generator.

### Honest Scope (Important for Your Report)
- Inspects only the side(s) shown in the uploaded photo(s). Unseen sides (roof, underside, back) are listed as **"Not inspected"**.
- Severity (`Low` / `Medium` / `High`) is a **simple size + type estimate**, not a structural measurement (a 2D photo cannot measure dent depth).

---

## 2. Minimal Tech Stack (Just 6 Core Tools)

| Tool | What It Does |
|---|---|
| **Python (3.10 or 3.11)** | Main programming language |
| **PyTorch + Ultralytics YOLO** | Trains and runs the damage detector (`yolo11n.pt` / `yolo11s.pt`) |
| **PaddleOCR** | Pretrained OCR to read painted container IDs |
| **OpenCV + Pillow + `imagehash`** | Load/draw boxes on images and remove duplicate dataset images |
| **ReportLab** | Creates the downloadable PDF inspection report |
| **Streamlit** | Simple web page to upload photos, see results, and download the PDF |

*(Optional for dataset cleanup/viewing: Roboflow web UI to browse/check labels, and Git to save your code.)*

---

## 3. Simple Project Folder Structure

Keep everything small and easy to navigate:

```text
container-inspection/
├── data/
│   ├── raw/                 # Downloaded datasets (untouched)
│   └── processed/           # Cleaned train / val / test folders + data.yaml
├── demo_images/             # 5–10 test/demo photos (NEVER used for training)
├── models/                  # Saved best.pt weights
├── src/
│   ├── prep_data.py         # Merge classes, remove duplicates, split 70/15/15
│   ├── detect.py            # Run YOLO damage detection on an image
│   ├── ocr_id.py            # Run PaddleOCR + fix O/0, I/1, S/5, B/8 + check digit
│   ├── severity.py          # Simple Low / Medium / High rule
│   └── make_pdf.py          # Generate PDF report using ReportLab
├── train.py                 # Train YOLO and print evaluation metrics
├── app.py                   # Streamlit web app
└── notes.md                 # Track dataset sources and training results
```

---

## 4. Step-by-Step Working Plan

### Step 1: Setup & Save Your Demo Photos
1. Create the folders above and set up a Python virtual environment.
2. Install the core packages:
   ```bash
   pip install torch torchvision ultralytics paddleocr opencv-python pillow imagehash reportlab streamlit
   ```
   *(Tip: If `paddlepaddle-gpu` conflicts with PyTorch CUDA, install CPU `paddlepaddle`—OCR on a few photos is still very fast on CPU.)*
3. Collect **10–15 good container photos** from the internet (with readable IDs, some damaged, some clean) and put them in `demo_images/`. **Never train on these.**
4. Verify your GPU works (`torch.cuda.is_available()`) and run stock `yolo11n.pt` + `PaddleOCR` on one image just to make sure everything runs.

---

### Step 2: Prepare a Clean Dataset (No Duplicate Leakage)
1. Download **1 or 2 public datasets** (for example from Roboflow Universe CC-BY-4.0 or IEEE DataPort) into `data/raw/`. Record the links and licenses in `notes.md`.
2. Map all dataset labels into **4 classes**:
   - `0`: `dent`
   - `1`: `rust`
   - `2`: `hole`
   - `3`: `scratch`
   *(Drop unclear classes like `deframe`, or check 20 sample images to be sure labels match what you see.)*
3. **Remove near-duplicate images (`src/prep_data.py`):** Roboflow exports often include augmented copies of the same photo. Use `imagehash.phash()` to group nearly identical photos and keep only 1 per group.
4. **Split the unique images:** `70% train`, `15% val`, `15% test`.
5. **Add clean container photos:** Include ~10% undamaged container photos (with empty `.txt` label files) in `train` and `test` so the model learns not to flag shadows or clean walls as damage.

---

### Step 3: Train & Tune the Damage Detector (`train.py`)
Start small so it runs comfortably on a 6 GB GPU (like RTX 4050):
1. **Run 1 (Baseline):** Train `yolo11n.pt` at `imgsz=640`, `epochs=50–80`, `batch=8`.
2. **Run 2 (Better model):** Train `yolo11s.pt` at `imgsz=640` (or `batch=4`, `imgsz=960` if small scratches/dents are missed).
3. **Run 3 (Tuning):** Try adjusting confidence threshold on `val` (e.g. `0.25` vs `0.35`) to reduce false alarms on clean containers.
4. **Record in `notes.md`:** For each run, write down `mAP@50`, `Precision`, `Recall`, per-class results, and save the confusion matrix plot that YOLO generates automatically.
5. Keep the best weights as `models/best.pt`.

---

### Step 4: Container ID Reader (`src/ocr_id.py`)
1. Run `PaddleOCR` on the uploaded photo to extract all detected text boxes.
2. Look for text that roughly matches an ISO 6346 container ID (**4 letters + 7 digits**, e.g., `CSQU3054383`), including cases where the 4 letters and 7 digits appear on two nearby lines.
3. **Fix common OCR confusions by position:**
   - First 4 characters (letters): `0 -> O`, `1 -> I`, `5 -> S`, `8 -> B`
   - Last 7 characters (digits): `O -> 0`, `I -> 1`, `S -> 5`, `B -> 8`
   - Check that the 4th character is `U`, `J`, or `Z`.
4. **Verify with the ISO 6346 check-digit function** (already provided in [plan.md Appendix A](file:///home/saran/Work/DL%20Project/plan.md#L494-L538)).
   - If valid -> show the ID + `"VALID"`.
   - If invalid or not found -> show `"UNREADABLE"` (plus the raw guess if helpful, marked unverified).
5. *(Optional bonus)* Also match nearby 4-character size/type codes like `22G1` (20ft) or `45G1` (40ft high-cube) using a tiny Python dictionary.

---

### Step 5: Simple Severity & PDF Report (`src/severity.py` + `src/make_pdf.py`)
1. **Per-defect severity score:**
   ```python
   score = class_weight * (box_area / image_area) * confidence
   ```
   - Weights: `hole = 3`, `dent = 2`, `rust = 2`, `scratch = 1`
   - Convert score into **Low / Medium / High** using simple thresholds (e.g., `< 0.02` = Low, `0.02–0.08` = Medium, `> 0.08` = High).
   - Overall container severity = the highest severity found (or `"None"` if 0 defects).
2. **Annotated Image:** Use OpenCV to draw bounding boxes, class names, and confidence scores on a copy of the image.
3. **PDF Report (`ReportLab`):** Include:
   - Date, filename, Container ID (`VALID` or `UNREADABLE`)
   - Which side(s) were uploaded vs `"Not inspected"`
   - Defect count table (`dent`, `rust`, `hole`, `scratch`) + overall severity estimate
   - The annotated image(s)
   - Clear disclaimer: *"Visible surface damage only; rule-based estimate; not a certified inspection."*

---

### Step 6: Build the Streamlit App (`app.py`)
Keep `app.py` to one clean page:
1. File uploader allowing **1 or more container photos** (`.jpg`, `.png`).
2. Optional dropdown for each photo (`Front / Doors`, `Left Side`, `Right Side`, `Unknown`).
3. **"Inspect Container"** button -> runs `detect.py`, `ocr_id.py`, `severity.py`, `make_pdf.py`.
4. Displays:
   - Container ID badge (`VALID` / `UNREADABLE`)
   - Annotated photo(s) with bounding boxes
   - Defect summary table & severity label
   - **"Download PDF Report"** button
5. Add a **"Load Sample Demo"** button that loads one pre-saved example from `demo_images/` just in case anything hiccups during presentation.

---

## 5. What to Show in Your Final Project Report (DL Evaluation)

Even with a simple image-based system, you can present solid Deep Learning experiments:
1. **Dataset & Anti-Leakage:** Explain how removing duplicate images with `imagehash` gave you an honest test split.
2. **Model Comparison (Your Experiment Table):**
   - `yolo11n` (640) vs `yolo11s` (640 / 960) — report `mAP@50`, Precision, Recall per class (`dent`, `rust`, `hole`, `scratch`), and clean-image false positives.
3. **OCR Before vs After Check Digit:** Show accuracy on 15–20 test photos **raw PaddleOCR** vs **PaddleOCR + positional fix + check digit**.
4. **Failure Analysis (3–5 Real Mistakes):** Show images where your model failed (e.g., shadow mistaken for a dent, rusted text misread by OCR, tiny scratch missed) and explain why.

---

## 6. Definition of Done

- [ ] `models/best.pt` trained on a deduplicated dataset with real test metrics recorded
- [ ] `ocr_id.py` passes the ISO 6346 check-digit test cases and handles unreadable IDs cleanly
- [ ] `app.py` lets you upload container photo(s), view detections + ID, and download a PDF report
- [ ] Final report & slides include your dataset info, model metrics, before/after OCR check, failure examples, and limitations
