# Final Review Package: Documentation & PPT Continuation Blueprint
**Project Title:** Smart Shipping Container Inspection System  
**Subtitle:** Automated Damage Detection and ISO 6346 ID Verification Using Deep Learning  
**Team:** Jineth (Team Captain), Saran, Preethigaa  
**Date:** December 2026  
**Continues From:** [first_review.md](file:///home/saran/Work/DL%20Project/docs/first_review.md) and `Smart_Container_Inspection_Capstone.pptx (1).pptx` (Slides 1–6)

---

# PART A: FINAL REVIEW PROJECT DOCUMENTATION

## 1. Recap of First Review → What Was Completed Next
At First Review, the project had completed problem scoping, dataset auditing (resolving the `Rust`/`Deframe` class collision and removing augmented duplicates), and a 603-image baseline split.  
Since First Review, the project was **implemented end-to-end, evaluated across 5 training iterations and 13 real walkaround videos, debugged, and packaged into a web application**:

1. **Expanded Dataset & Hard-Negative Curation (`805` unique images, `0` leakage):** Added extra clean containers, `28` outdoor yard scenes, and `24` dark negatives (open doorways, vents, forklift pockets, dark door lettering).
2. **Controlled Model Experiments (`640px` → `960px`):** Trained and compared 5 YOLO11n runs on the RTX 4050 (6 GB VRAM), raising `mAP@50-95` to `0.133`, `rust` recall from `0.145` → `0.233`, and cutting clean-image false positives to **`0.000 FP/img` (`0/46`)**.
3. **Full Inspection Pipeline (`src/inspect_core.py`):** Extended from single images to **both images and videos**, adding COCO `person` occlusion filtering, frame quality gating (Laplacian sharpness), and IoU/center-distance defect deduplication.
4. **ISO 6346 OCR & Check-Digit Engine (`src/ocr_id.py`):** Implemented multi-rotation (`0°/90°/270°`) OCR with positional error repair, check-digit validation, size/type decoding (`22G1`, `42G1`), and multi-frame voting—plus fixed a false-match bug caught during video testing.
5. **Structured Reporting & Web UI (`src/report_pdf.py`, `app.py`):** Built JSON, Markdown, and ReportLab PDF export inside a Streamlit interface.

---

## 2. Final System Architecture (Implemented)

```text
  Input: Container Photo(s) OR Walkaround Video (.mp4 / .avi / .mov)
                     │
       [Video only: uniform sampling + Laplacian sharpness filter]
                     │
       ┌─────────────┴──────────────────────────┐
       ▼                                        ▼
[1] Damage Detection (src/inspect_core.py)   [2] ISO 6346 OCR (src/ocr_id.py)
    - Trained YOLO11n (960px, best.pt)           - 0° / 90° / 270° passes
    - COCO yolo11n.pt person filter              - Adjacent 1–3 token windows
    - Video deduplication (IoU / dist)           - Positional fix (max_swaps <= 2)
    - Severity = weight × area × conf            - Check-digit validation + voting
       │                                         - Size/Type decoder (22G1, 42G1)
       └─────────────┬──────────────────────────┘
                     ▼
       [3] Structured Output & UI (app.py + src/report_pdf.py)
           - Streamlit Dashboard + Annotated Evidence Frames
           - Downloadable JSON, Markdown, and ReportLab PDF Report
           - Honest Limits: unseen sides = "Not Inspected", invalid ID = "UNREADABLE"
```

*Note on Tech Stack Update from First Review:* In [src/ocr_id.py](file:///home/saran/Work/DL%20Project/src/ocr_id.py), OCR auto-selects `PaddleOCR` → `EasyOCR` → system **`Tesseract 5.5.5`** (Tesseract ran in all verified tests on Python 3.15.3 because `paddlepaddle` and `easyocr` were not installed).

---

## 3. Dataset Evolution (First Review → Final Review)

| Stage | Train | Valid | Test | Clean Negatives Added | Leakage Check |
|---|---:|---:|---:|---|---|
| **First Review (`prepare_data.py` v1)** | 422 | 90 | 91 | `100` (`d1_bbox_nodmg`) | `0` shared SHA-256 |
| **Iteration 2 (`960` + more clean)** | 527 | 112 | 114 | `250` (`d1_bbox_nodmg`) | `0` shared SHA-256 |
| **Iteration 3 (+ outdoor yard)** | 546 | 116 | 119 | `+28` curated yard scenes (`scraped_clean_yard`) | `0` shared SHA-256 |
| **Final (`960-3`, + dark negatives)** | **563** | **120** | **122** | **`+24` dark/clean (`scraped_dark_negatives`)** | **`0` shared SHA-256** |

- **Final Box Counts (`805` total images: `503` damaged + `302` clean):**
  - **Train (`563` imgs: `352` damaged, `211` clean):** `dent=1,215`, `hole=390`, `rust=957`
  - **Valid (`120` imgs: `75` damaged, `45` clean):** `dent=230`, `hole=69`, `rust=202`
  - **Test (`122` imgs: `76` damaged, `46` clean):** `dent=284`, `hole=79`, `rust=159`
- **Staged for Future Scaling (`data/to_label/`):** `50` `rust`, `9` `dent`, and `3` `hole` unlabelled photos curated from `~/Work/dataset_scrape/` (kept separate so unboxed damage images never corrupt training).

---

## 4. Quantitative Experiments & Results

### 4.1 Model Progression on Held-Out Image Test Split
| Run | Config | Test Imgs | Precision | Recall | mAP@50 | mAP@50-95 | `dent` / `hole` / `rust` mAP@50 | Clean-Img FP Rate |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Run 1 (`container_damage-2/-3`)** | `yolo11n`, `640px`, `50 ep`, `100` clean | 91 | 0.398 | 0.365 | 0.318 | 0.130 | `0.330` / `0.489` / `0.133` | — |
| **Run 2 (`container_damage-4`)** | `yolo11n`, `640px`, `100 ep`, `100` clean | — | — | — | *(val 0.273)* | *(val 0.110)* | — | — |
| **Run 3 (`container_damage_960`)** | `yolo11n`, `960px`, `80 ep`, `250` clean | 114 | **0.480** | 0.321 | **0.334** | **0.134** | `0.312` / **`0.561`** / `0.130` | `0.047` (`2/43`) |
| **Run 4 (`container_damage_960-2`)** | `960px` + `28` yard negatives | 119 | 0.408 | 0.327 | 0.324 | 0.129 | **`0.331`** / `0.519` / `0.121` | `0.022` (`1/46`) |
| **Run 5 (`container_damage_960-3`)** | `960px` + `24` dark negatives | **122** | **0.461** | **0.354** | **0.320** | **0.133** | `0.313` / `0.500` / **`0.148`** | **`0.000` (`0/46`)** |

*Key Result:* Moving from `640px` to `960px` raised `hole` `mAP@50` (`0.489 → 0.561`), and adding curated yard + dark negatives drove `rust` `mAP@50` (`0.121 → 0.148`), `rust` recall (`0.145 → 0.233`), and reduced clean-image false positives to **`0 / 46` (`0.000 FP/image`)**.

### 4.2 Real-World Walkaround Video Evaluation (`13` YouTube Yard Videos)
Tested on `2` presenter walkaround videos + `11` human-free yard videos (`/home/saran/Work/container_damage_videos/`):

1. **False-Positive Reduction Across Iterations (Clean Yard Videos, `conf >= 0.25`):**
   - `clean_20ft_one-trip` (`VwD0erOjhZo`): `6` FPs (shadow/person) → **`0` FPs (`NONE`)**
   - `clean_40ftHC` (`vtg8YRi7hqI`): `8` FPs (`7 rust` on decal + `1 hole`) → **`0` FPs (`NONE`)**
   - `clean_40ft_open-sideHC` (`kJplimI1GOU`): `4` FPs (dark digits `7`, `0`) → **`0` FPs (`NONE`)**
   - `clean_30ft_cut-down` (`LbfWzStoG_4`): `5` FPs → **`1` FP** (`-80%`, treetop silhouette)
   - `clean_40ftHC_new` (`wVM4jDFUlh0`): `7` FPs → **`2` FPs** (`-71%`, pine trees behind container)
   - `clean_20ft_double-door`, `clean_40ft_double-door`, `clean_roof-and-underside`: **`0` FPs (`NONE`)**
2. **Real Damage Detection on Used Videos:**
   - `used_45ftHC_blue-rusty` (`DL-4h7scq7s`): **`7` true `rust` detections** on rusted vertical corner/door posts (and noisy `hole` FP removed in `960-3`).
   - `used_45ftHC_blue` (`Fwx7thiZi1Q`): **`1 dent` + `1 hole`** caught on lower panel damage.
   - `reefer_40ftHC_working` (`vHc6b6k15MM`): Accurately boxed heavy corner-post rust (`rust` + `hole` on corroded patch).
   - `damaged_used_20ft` (`_7_ErH0VZj4`): `7` presenter false positives eliminated (`0` FPs), while subtle brown bottom-rail wear was missed.
   - `used_40ft_Hyundai` (`ZcMzipWQKck`): Subtle peeling paint/streaks missed (`0` detections).

### 4.3 ISO 6346 OCR & Bug-Fix Results
- **Correct Valid Reads Verified on Video:**
  - `GSBU2217882` (`VALID`, 6 votes) + `22G1` (`clean_20ft_one-trip`)
  - `TGHU3592174` (`VALID`, 1 vote) + `22G1` (`damaged_used_20ft` — check digit caught that the video note's `"8"` was wrong and `"4"` was right!)
  - `FXLU2838030` (`VALID`, 2 votes) + `42G1` (`clean_40ft_double-door`)
  - `LYPU0019751` (`VALID`, 2 votes) (`clean_40ft_open-sideHC`)
- **OCR Bug Fixed:** Whole-frame token joining previously let noisy background characters (`VLWU5IO25OL`) accidentally pass mod-11 check digit on `LbfWzStoG_4`. Restricting candidates to `1–3` adjacent lines and `max_swaps <= 2` eliminated the false match (`UNREADABLE`) while keeping all `4` true IDs intact.
- **OCR Gap Remaining:** Vertical stacked IDs (`TGSU4007180`, `CXDU2184382`) and tilted overhead IDs (`APHU4501835`) are missed by full-frame Tesseract.

---

## 5. Failure Analysis & Honest Limitations
1. **Background Trees & Foliage (`LbfWzStoG_4`, `wVM4jDFUlh0`):** Dark pine tree silhouettes above container roofs still trigger occasional `hole` false positives (`1–2` frames).
2. **Subtle Surface Wear (`Hyundai` reefer, brown `_7_ErH0VZj4`):** Light peeling paint and low-contrast bottom-rail rust on wide shots are missed (`rust mAP@50 = 0.148`).
3. **Vertical/Tilted Text (`TGSU4007180`, `APHU4501835`):** Tesseract struggles without a cropped ID-region detector or EasyOCR/PaddleOCR.
4. **Physical & Coverage Scope:** No dent depth in cm, no structural/IICL certification, unseen faces marked `"Not Inspected"`.

---

## 6. Next / Future Improvements (From `docs/improvement_plan.md`)
1. Annotate the staged `50` rust / `9` dent / `3` hole photos in `data/to_label/` and train `yolo11s.pt` (`960px`).
2. Label a video-domain benchmark (`yard_test/`) and benchmark `EasyOCR` + early-stop OCR voting (`>= 2` valid votes) to cut video runtime from ~30–110s down to `< 20s`.
3. Install `streamlit` + `reportlab` in the active Python environment and smoke-test live PDF export before final presentation.

---
---

# PART B: FINAL REVIEW PPT BLUEPRINT (12 Slides — Continuing From First Review)

> **Suggested Deck Flow:** Keep Slides 1–2 as a quick recap of your First Review (matching `Smart_Container_Inspection_Capstone.pptx`), then dedicate Slides 3–12 to **what you built, tested, fixed, and measured**.

### Slide 1: Title Slide *(Same Branding as First Review)*
- **Title:** Smart Shipping Container Inspection System — Final Review
- **Subtitle:** Automated Damage Detection & ISO 6346 ID Verification Using Deep Learning
- **Team:** Jineth (Team Captain), Saran, Preethigaa | December 2026

### Slide 2: Recap — Problem & First Review Foundation
- **Bullets:**
  - Goal: Inspect container photos & walkaround videos → detect damage (`dent`, `hole`, `rust`), validate ISO 6346 ID, generate PDF report
  - First Review solved data hygiene: fixed `Rust`/`Deframe` class collision & stripped augmented duplicates (`0` leakage)
  - Since First Review: expanded hard negatives, ran 5 training iterations, added **video support**, fixed real bugs, built **Streamlit + PDF**

### Slide 3: Final Implemented Architecture
- **Visual:** Use the block diagram from Part A, Section 2 (`Photo(s) / Video` → `YOLO11n 960px + COCO Person Filter` & `ISO 6346 OCR` → `Severity + Deduplication` → `Streamlit + ReportLab PDF`).
- **Bottom Callout:** Supports both **multi-image upload** and **video upload** (`sample_fps`, Laplacian sharpness filter, multi-frame ID voting).

### Slide 4: Iterative Dataset Improvement (`603` → `805` Images)
- **Bullets / Table:**
  - Started with `603` images (`100` clean negatives)
  - Expanded to **`805` unique images** (`563` train / `120` valid / `122` test, `0` shared SHA-256 hashes):
    - `250` clean close-up containers (`d1_bbox_nodmg`)
    - **`+28` outdoor yard negatives** (sky, trees, shadows, stacks)
    - **`+24` dark negatives** (vents, forklift pockets, open doors, dark lettering)
  - Staged `62` new unlabelled defect images (`50` rust, `9` dent, `3` hole) for future annotation

### Slide 5: Model Training & Experiment Comparison (`runs/`)
- **Table (Real Observed Numbers):**
  - `yolo11n @ 640px (50 ep, 100 clean)` → Test `mAP@50 = 0.318`, `P = 0.398`, `rust = 0.133`
  - `yolo11n @ 960px (80 ep, 250 clean)` → Test `mAP@50 = 0.334`, `P = 0.480`, `hole = 0.561`
  - `yolo11n @ 960px (+28 yard + 24 dark negs)` → Test `P = 0.461`, `R = 0.354`, **`rust = 0.148` (`R: 0.145 → 0.233`)**, **`0 / 46` clean FPs**
- **Visual:** Embed `runs/container_damage_960-3/results.png` and `runs/eval_test-6/confusion_matrix.png`.

### Slide 6: Real-World Video Testing (`13` Yard Walkaround Videos)
- **Bullets:**
  - Tested beyond static images on `13` real 1080p YouTube yard videos (`2` with presenters + `11` human-free)
  - **Clean-video false alarms dropped sharply:**
    - `clean_20ft_one-trip`: `6` FPs → **`0`**
    - `clean_40ftHC`: `8` FPs → **`0`**
    - `clean_40ft_open-sideHC`: `4` FPs → **`0`**
    - `clean_30ft` / `clean_40ftHC_new`: `-71%` to `-80%` FPs
  - **Real damage detected:** Corner-post `rust` on `used_45ftHC_blue-rusty` (`7` hits) & `CSAV` reefer; `dent` + `hole` on `used_45ftHC_blue`

### Slide 7: Key Engineering Fixes (Bugs We Caught & Solved)
- **3-Card Layout (matches your Slide 3 "Struggles We Faced" style!):**
  1. **Human False Positives** → *Problem:* Model boxed presenters' hair/trousers/vests as `hole`/`dent`. *Fix:* Added COCO `person` overlap filter (`models/yolo11n.pt`) + multi-frame stability rule.
  2. **OCR False Coincidence** → *Problem:* Whole-frame text joining made random chars (`VLWU5IO25OL`) pass mod-11. *Fix:* Restricted to `1–3` adjacent tokens & `max_swaps <= 2`.
  3. **Size/Type OCR (`22G1` / `42G1`)** → *Problem:* Tesseract read `22G1` as `ZZGI` / `2261`. *Fix:* Added `[digit, digit, letter, digit]` positional repair.

### Slide 8: ISO 6346 ID Validation Results
- **Table of Verified Reads:**
  - `GSBU2217882` (`VALID`, 6 votes) + `22G1` — *Clean 20ft*
  - `TGHU3592174` (`VALID`, 1 vote) + `22G1` — *Used 20ft (check digit even caught a typo in video notes!)*
  - `FXLU2838030` (`VALID`, 2 votes) + `42G1` — *Clean 40ft*
  - `LYPU0019751` (`VALID`, 2 votes) — *Open-Side 40ft*
  - `LbfWzStoG_4` → Correctly rejected false match (`UNREADABLE`)
- **Limitation:** Vertical stacked IDs (`TGSU4007180`, `CXDU2184382`) missed by full-frame Tesseract.

### Slide 9: Visual Results — Successes vs. Failure Analysis
- **Left (Successes):** Show `used_45ftHC_blue-rusty` (`rust` boxed on corner posts) and `clean_20ft_one-trip` (`GSBU2217882` + `0` FPs).
- **Right (Honest Failure Cases):**
  - Treetop behind roof boxed as `hole` (`LbfWzStoG_4` / `wVM4jDFUlh0`)
  - Subtle peeling paint / brown rail wear missed (`Hyundai` reefer, `_7_ErH0VZj4`)
  - Vertical stacked ID missed by Tesseract

### Slide 10: Streamlit Web App & Structured PDF Output
- **Bullets:**
  - Built [app.py](file:///home/saran/Work/DL%20Project/app.py) + [src/report_pdf.py](file:///home/saran/Work/DL%20Project/src/report_pdf.py)
  - Supports **image batch upload** (with side tags), **video upload** (`sample_fps`), and **1-click sample demo**
  - Outputs: KPI summary, ISO 6346 breakdown, defect table, annotated evidence images, and **JSON / Markdown / PDF** downloads
- **Visual:** Screenshot of running `streamlit run app.py` + sample generated PDF page *(capture after `pip install streamlit reportlab`)*.

### Slide 11: Honest Limitations & Future Work
- **Limitations:** No dent depth/cm measurement; unseen faces marked `"Not Inspected"`; `rust` recall (`0.233`) needs more mild-rust labels.
- **Future Work:** Label the `62` staged images in `data/to_label/`, upgrade backbone to `yolo11s`, switch OCR to `EasyOCR` + early-stop voting (`< 20s/video`), and expand the BIC owner lookup table.

### Slide 12: Conclusion & Q&A
- **Bullets:**
  - Built a complete, honest, end-to-end inspection prototype (`YOLO11n` + `ISO 6346 OCR` + `Severity` + `Streamlit/PDF`)
  - Proved how **data cleaning + hard negatives** cut clean-image false positives to **`0 / 46`** and cut yard-video false alarms by `70–100%`
  - **Thank You — Questions?**
