# First Review Package: Documentation & PPT Content
**Project Title:** Smart Shipping Container Inspection System Using Deep Learning 
**Project Folder:** `/home/saran/Work/DL Project/`  
**Current Stage:** First Review (Problem Definition, Architecture, Dataset Preparation Complete; Model Training Next)

---

# PART A: FIRST REVIEW DOCUMENTATION (Ready for Report / Word / Docs)

## 1. Project Overview & Abstract
Manual inspection of shipping containers at ports and depots is slow, repetitive, and prone to missed defects or recording errors. This project builds a beginner-friendly, automated **image-based shipping container inspection system** using Deep Learning. Given one or more photos of a shipping container, the system performs three tasks:
1. **Detects visible surface damage** (`dent`, `hole`, `rust`) using a fine-tuned **YOLO11** object detector.
2. **Reads and validates the container ID** painted on the container body using **PaddleOCR**, positional character correction (`O/0`, `I/1`, `S/5`, `B/8`), and **ISO 6346 check-digit verification**.
3. **Estimates severity and generates a PDF report** (via **ReportLab**) inside a simple **Streamlit** web interface, clearly stating which container sides were inspected and which were not.

---

## 2. Problem Statement & Motivation
- **High inspection volume:** Container yards handle large numbers of containers daily, where manual logging of IDs and surface damage is slow and inconsistent.
- **No barcodes on containers:** Unlike retail parcels, shipping containers carry **painted or stencilled ISO 6346 alphanumeric codes** (e.g., `CSQU3054383`), which wear, rust, or suffer lighting glare—requiring OCR plus mathematical validation.
- **Data quality traps in public datasets:** Raw community datasets often contain inconsistent class IDs and augmented duplicate images split across train and test sets, leading to artificially inflated accuracy unless cleaned properly.

---

## 3. Objectives & Scope

### 3.1 Objectives (In Scope)
- Build a clean, leak-free container damage dataset covering **`dent`**, **`hole`**, and **`rust`**, including **undamaged (clean) container negatives** to minimize false alarms.
- Train and evaluate a lightweight **YOLO11n** object detector suitable for a 6 GB VRAM laptop GPU (RTX 4050).
- Implement an **ISO 6346 Container ID reader** with positional error correction and check-digit verification (flagging failed reads honestly as `"UNREADABLE"`).
- Compute a rule-based severity estimate (`Low` / `Medium` / `High`) from defect class, box area ratio, and model confidence.
- Deliver an end-to-end **Streamlit web app** that outputs annotated images and a downloadable **PDF inspection report**.

### 3.2 Out of Scope (Explicit Limitations)
- **Image-based input only** (individual photos of visible sides, not real-time port video streaming).
- **Visible surfaces only:** Unphotographed sides (`roof`, `underside`, hidden faces) are marked **"Not inspected"**, never assumed undamaged.
- **No depth or structural safety measurement:** A 2D RGB image cannot measure dent depth or certify structural/IICL compliance; severity is strictly an automated visual estimate.

---

## 4. System Architecture

```text
  Uploaded Container Photo(s) (.jpg / .png)
                     │
       ┌─────────────┴─────────────┐
       ▼                           ▼
[1] Damage Detection        [2] Container ID Pipeline
    (YOLO11n fine-tuned)        - PaddleOCR text detection & recognition
    - Classes: dent,            - Pattern match (4 letters + 7 digits)
      hole, rust                - Positional fix: O/0, I/1, S/5, B/8
    - Bounding boxes +          - ISO 6346 check-digit verification
      confidence scores           (Valid ID  OR  "UNREADABLE")
       │                           │
       └─────────────┬─────────────┘
                     ▼
       [3] Rule-Based Severity & Annotation
           - score = class_weight × (box_area / image_area) × confidence
           - Weights: hole = 3, dent = 2, rust = 2
           - OpenCV annotated image(s)
                     │
                     ▼
       [4] PDF Report (ReportLab) & Web UI (Streamlit)
           - Container ID status, inspected vs. not-inspected sides,
             defect counts, severity estimate, annotated images, disclaimers
```

---

## 5. Dataset Engineering & Leakage Audit (Completed)

### 5.1 Raw Data Sources Collected (in `./Data/`)
1. **`d1_bbox_mc`** (from `Guztavu/container-damage`, Hugging Face): 449 damaged container images (`0: Dent`, `1: Hole`, `2: Rust`).
2. **`d1_bbox_nodmg`** (from `Guztavu/container-damage`, Hugging Face): 791 undamaged container images with empty label files (clean negatives).
3. **`Container Damage Dataset`** (Roboflow Universe `marsa-project/constatus-bwjgg`, CC BY 4.0): 683 labelled files (`0: Dent`, `1: Hole`, `2: Deframe`).

### 5.2 Data Quality Issues Discovered & Fixed (`prepare_data.py`)
During dataset inspection, three critical issues were identified and resolved:
1. **Class ID `2` collision:** In `d1_bbox_mc`, class `2` represents **`Rust`**, whereas in `Container Damage Dataset`, class `2` represents **`Deframe`**. Merging directly would corrupt class `2`.  
   *Fix:* Dropped `Deframe` annotations and excluded `Deframe`-only images (130 files) so `0: dent`, `1: hole`, `2: rust` remain consistent.
2. **Offline augmentation leakage:** `Container Damage Dataset` contained only ~70 base images (`1.JPG`–`70.JPG`) expanded via 9 offline augmentation prefixes (`cc_`, `fh_`, `fv_`, `gn_`, `pn_`, `rb_`, `rc_`, `rs_`, `sn_`) scattered across `train`, `valid`, and `test`—including exact SHA-256 duplicates across splits (e.g., `train/58.JPG` == `valid/61.JPG`).  
   *Fix:* Retained only unaugmented base images (`54` unique images with `Dent`/`Hole`) and discarded augmented copies before splitting.
3. **Exact duplicates in clean negatives:** `d1_bbox_nodmg` contained 129 exact SHA-256 duplicate groups.  
   *Fix:* Deduplicated using SHA-256 hashes and sampled `100` unique clean images (~16.6% of the dataset) so the detector learns background rejection without drowning out defect examples.

### 5.3 Final Verified Dataset Split (in `./dataset/` via `data.yaml`)
- **Classes:** `0: dent`, `1: hole`, `2: rust`
- **Split Ratio:** 70% Train / 15% Validation / 15% Test (deterministic `seed=42`)
- **Leakage Verification:** Automated SHA-256 check passed with **0 shared image hashes** across `train`, `valid`, and `test`.

| Split | Total Images | Damaged | Clean (Negatives) | `dent` boxes | `hole` boxes | `rust` boxes |
|---|---:|---:|---:|---:|---:|---:|
| **Train** | 422 | 352 | 70 | 1,215 | 390 | 957 |
| **Valid** | 90 | 75 | 15 | 230 | 69 | 202 |
| **Test** | 91 | 76 | 15 | 284 | 79 | 159 |
| **Total** | **603** | **503** | **100** | **1,729** | **438** | **1,318** |

---

## 6. Methodology & Technology Stack

### 6.1 Minimal Tech Stack (6 Core Tools)
| Layer | Tool / Framework | Role |
|---|---|---|
| **Language** | Python | Core implementation |
| **Deep Learning / Detection** | PyTorch + Ultralytics **YOLO11** (`yolo11n.pt`) | Damage detection (`dent`, `hole`, `rust`) |
| **OCR** | **PaddleOCR** + custom ISO 6346 Python validator | Reading & validating container IDs |
| **Image & Data Processing** | OpenCV, Pillow, `imagehash` / `hashlib` | Image I/O, bounding-box drawing, deduplication |
| **Reporting** | **ReportLab** | Generating structured PDF inspection reports |
| **Web Interface** | **Streamlit** | Uploading photos, viewing results, downloading PDFs |

### 6.2 Model Training Setup (`train.py`)
- **Base Model:** `yolo11n.pt` (lightweight architecture selected for fast experimentation and 6 GB VRAM efficiency).
- **Hyperparameters:** `epochs=50`, `imgsz=640`, `batch=8`, `workers=2`, `seed=0`, auto GPU/CPU device selection.
- **Evaluation Plan:** Report `mAP@50`, `mAP@50-95`, Precision, Recall, Confusion Matrix on `valid` and held-out `test`, plus false-positive check on clean container images.

### 6.3 ISO 6346 Container ID Validation
- **Format:** 11 characters = 3-letter owner code + 1 equipment category (`U`, `J`, or `Z`) + 6 serial digits + 1 check digit (e.g., `CSQU3054383`).
- **Positional Error Correction:** Fixes common OCR swaps before validation (`0↔O`, `1↔I`, `5↔S`, `8↔B`).
- **Check-Digit Safeguard:** Letters map to numeric values starting at `A=10` (skipping multiples of 11); each of the first 10 characters is weighted by $2^i$ ($i = 0 \dots 9$), summed, and checked against `(sum % 11) % 10`. Invalid IDs are rejected and labelled `"UNREADABLE"` rather than showing false IDs (e.g., `CSQU3054383` → `VALID`, `CSQU3054384` → `INVALID`).

---

## 7. Project Progress & Execution Roadmap

| Phase | Task | Status |
|---|---|---|
| **1. Planning & Scoping** | Simplified image-based architecture & tech stack (`working_plan.md`) | **Completed** |
| **2. Data Acquisition & Audit** | Downloaded datasets, detected class collision & augmentation leakage | **Completed** |
| **3. Dataset Preparation** | Built leak-free 603-image dataset via `prepare_data.py` & `data.yaml` | **Completed** |
| **4. Environment & Training Script** | Created `.venv`, `requirements.txt`, and `train.py` (syntax verified) | **Completed** |
| **5. Model Training & Tuning** | Run `train.py`, inspect metrics/confusion matrix, compare 1–2 runs | **Next Step** |
| **6. OCR & Check-Digit Module** | Implement `ocr_id.py` and test raw vs. check-digit accuracy | **Planned** |
| **7. Severity, PDF & Streamlit UI** | Implement `severity.py`, `make_pdf.py`, and `app.py` | **Planned** |
| **8. Final Testing & Report** | Failure analysis (3–5 cases), documentation, and final demo | **Planned** |

---

## 8. Expected Outcomes & Risk Mitigation
- **Expected Outputs:** Trained `best.pt` weights, verified test metrics, ISO 6346 ID accuracy comparison (raw vs. check-digit), working Streamlit demo app, and automated PDF inspection reports.
- **Key Risks Managed Early:**
  - *Fake high accuracy from duplicate images* → Solved via SHA-256 deduplication and stripping pre-augmented Roboflow clones.
  - *False alarms on undamaged containers* → Mitigated by adding 100 clean negative images across splits.
  - *Wrong container IDs in reports* → Prevented by strict ISO 6346 check-digit rejection.

---
---

# PART B: FIRST REVIEW PPT CONTENT (10-Slide Deck Blueprint)

> **Tip for your slides:** Keep text to short bullet points (max 4–5 lines per slide) and use large fonts + diagrams/tables. Use the **Speaker Notes** below each slide to explain verbally.

### Slide 1: Title Slide
- **Title:** Smart Shipping Container Inspection System
- **Subtitle:** Automated Damage Detection & ISO 6346 ID Verification Using Deep Learning
- **Metadata:** Course Project — First Review | Team / Student Name | Date
- **Speaker Notes:** Introduce the goal: automating shipping container photo inspection to detect surface damage, read container IDs reliably, and generate an inspection PDF.

---

### Slide 2: Problem Statement & Motivation
- **Bullets:**
  - Manual container inspection at yards/ports is slow and subjective
  - Containers do **not** use barcodes—IDs are painted/stencilled (ISO 6346), often faded or rusted
  - Public defect datasets often mix class labels or leak augmented duplicates across splits
  - Goal: Build a **simple, honest, end-to-end DL prototype** from container photos
- **Speaker Notes:** Explain why OCR + check-digit math is required instead of barcode scanning, and why we focused on a clean image-based pipeline.

---

### Slide 3: Objectives & Project Scope
- **Two-Column Layout:**
  - **In Scope:**
    - Detect 3 surface defects: **Dent, Hole, Rust**
    - Read & validate **ISO 6346 Container ID**
    - Estimate visual severity (**Low / Medium / High**)
    - Generate downloadable **PDF report** via **Streamlit**
  - **Out of Scope (Honest Limits):**
    - Unseen sides marked **"Not inspected"** (never "clean")
    - No 3D dent depth or structural safety certification
    - Offline photo processing (not live port deployment)
- **Speaker Notes:** Emphasize engineering honesty—reviewers appreciate clear boundaries and no overclaiming.

---

### Slide 4: System Architecture
- **Visual:** Clean 4-box flowchart (from Part A, Section 4):
  1. **Input:** Container Photo(s)
  2. **Parallel AI Processing:** YOLO11n Damage Detector + PaddleOCR & ISO 6346 Validator
  3. **Post-Processing:** Rule-Based Severity + OpenCV Annotated Image
  4. **Output:** ReportLab PDF Report + Streamlit Web App
- **Speaker Notes:** Walk through how a single uploaded photo flows into both damage detection and ID recognition, then merges into one structured PDF.

---

### Slide 5: Technology Stack (Simple & Lightweight)
- **Table / Icon Grid (6 Tools):**
  - **Python** — Core language
  - **PyTorch + Ultralytics YOLO11 (`yolo11n.pt`)** — Damage object detection
  - **PaddleOCR** — Pretrained OCR for container text
  - **OpenCV & Pillow** — Image handling & bounding-box annotation
  - **ReportLab** — Automated PDF report generation
  - **Streamlit** — Simple upload & download web interface
- **Speaker Notes:** Highlight that we train one lightweight DL model (`YOLO11n`, suited for 6 GB VRAM) and pair it with pretrained OCR and deterministic validation rules.

---

### Slide 6: Dataset Sources & Data Quality Findings
- **Bullets (Show Real Engineering Rigor!):**
  - Combined public datasets (`d1_bbox_mc`, `d1_bbox_nodmg`, `Container Damage Dataset`)
  - **3 Bugs Found & Fixed Before Training (`prepare_data.py`):**
    1. **Class `2` Collision:** `Rust` (dataset A) vs. `Deframe` (dataset B) → Dropped `Deframe` so class `2` = `rust` only
    2. **Augmentation Leakage:** Removed 9 offline augmented clones (`cc_`, `fh_`, `fv_`, etc.) scattered across train/val/test
    3. **Exact Duplicates:** Removed SHA-256 duplicates; sampled 100 clean negatives
- **Speaker Notes:** This is a major highlight for First Review—explain that catching dataset leakage early prevents fake 99% accuracy later.

---

### Slide 7: Cleaned Dataset Summary (Verified)
- **Table:**
  - **Total Unique Images:** **603** (503 damaged + 100 clean negatives)
  - **Train (70%):** 422 images (`dent: 1,215`, `hole: 390`, `rust: 957`)
  - **Valid (15%):** 90 images (`dent: 230`, `hole: 69`, `rust: 202`)
  - **Test (15%):** 91 images (`dent: 284`, `hole: 79`, `rust: 159`)
  - **Leakage Check:** **0 shared SHA-256 hashes** across Train / Valid / Test
- **Speaker Notes:** Point out the 100 clean container images included specifically to test and reduce false positives.

---

### Slide 8: Detection Model & ISO 6346 ID Pipeline
- **Left Side — YOLO11n Training Setup (`train.py`):**
  - Pretrained `yolo11n.pt`, `imgsz=640`, `epochs=50`, `batch=8`, `seed=0`
  - Evaluates on both `valid` and held-out `test` (`mAP@50`, Precision, Recall)
- **Right Side — ISO 6346 Validation Safeguard:**
  - Pattern: `3 Letters + U/J/Z + 6 Digits + 1 Check Digit`
  - Positional fix: `O↔0`, `I↔1`, `S↔5`, `B↔8`
  - Check-digit filter: `CSQU3054383` → **VALID** | `CSQU3054384` → **INVALID ("UNREADABLE")**
- **Speaker Notes:** Explain why the check digit prevents a 1-character OCR mistake from silently producing a wrong container number.

---

### Slide 9: Current Status & Next Milestones
- **Completed (Up to First Review):**
  - ✅ Simplified image-based architecture & plan finalized
  - ✅ Datasets audited, deduplicated, and split cleanly (`dataset/` + `data.yaml`)
  - ✅ Training script (`train.py`) and virtual environment (`.venv`) ready
- **Upcoming Work (Before Final Review):**
  - ⏳ Train YOLO11n & compare tuning runs (`mAP@50`, confusion matrix)
  - ⏳ Implement `ocr_id.py` (PaddleOCR + ISO 6346 check digit)
  - ⏳ Implement `severity.py`, `make_pdf.py`, and `app.py` (Streamlit UI)
  - ⏳ Conduct failure analysis & prepare final demo
- **Speaker Notes:** Clearly separate what is finished today (data engineering + pipeline setup) from what happens next (training + OCR/UI integration).

---

### Slide 10: Expected Outcomes & Q&A
- **Bullets:**
  - Quantified detection performance (`mAP@50`, per-class P/R, clean-image false positives)
  - Measured OCR accuracy **before vs. after** check-digit validation
  - Working end-to-end **Streamlit → PDF** inspection prototype
  - **Thank You — Questions?**

---

### Reviewer Q&A Cheat Sheet (For Verbal Defense)
1. **Why OCR instead of a barcode?**  
   Shipping containers use painted/stencilled ISO 6346 alphanumeric IDs, not barcodes.
2. **Why only 3 classes (`dent`, `hole`, `rust`) instead of `scratch` or `deframe`?**  
   Public datasets had strong counts for `dent`, `hole`, and `rust`, whereas `scratch` was rare/absent and `deframe` collided with class `2` (`rust`) in one source.
3. **Why did you remove ~600 images from `Container Damage Dataset`?**  
   Over 600 files were augmented copies (`cc_`, `fh_`, `fv_`, etc.) of ~70 base photos split across train/val/test. Keeping them would cause train/test leakage.
4. **Why include undamaged container images?**  
   Without clean negatives, detectors often misclassify shadows, rivets, or paint seams as dents or rust.
5. **Can your system measure dent depth or certify container safety?**  
   No. A single 2D photo has no depth information, so severity is strictly a rule-based visual estimate (`class_weight × area_ratio × confidence`).
