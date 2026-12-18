# Improvement Plan — Container Damage Detector, OCR & Pipeline

_Based on: test metrics (mAP@50 = 0.334 overall; rust 0.130 / dent 0.312 / hole 0.561),
13 yard/walkaround test videos, and a code audit of `src/inspect_core.py`,
`src/ocr_id.py`, `src/train.py`, `data/processed/` (Dec 2026)._

## 0. Ground truth from the current codebase (verified)

| Fact | Evidence |
|---|---|
| Dataset is small + panel-cropped | `data/processed`: train 546 imgs (194 empty, incl. 28 scraped clean yard scenes), valid 116, test 119. Boxes train: dent 1215, hole 390, rust 957 |
| Classes | `data.yaml`: 0=dent, 1=hole, 2=rust. No scratch, no id_region |
| Model/training | yolo11n (2.6M), imgsz 960, batch 4, epochs 80, patience 25 (`src/train.py`) |
| Person suppression is a second full YOLO pass | `_load_person_detector()` + `_overlaps_person()` in `inspect_core.py:148-165` — runs per frame, doubles inference cost, can delete true damage behind a person |
| OCR = full-frame, 3 rotations, every frame | `read_container_id_from_frame()` rotates 0/90/270 and runs Tesseract subprocess per rotation; called on every kept frame in `inspect_video()` |
| Tracking dedupe thresholds | IoU ≥ 0.20 **or** centre-distance ≤ 0.14 (normalised), 90-frame window (`inspect_core.py:432`) — splits tracks when the camera pans |
| BIC table has 16 prefixes | `BIC_OWNERS` lines 30–47; GSBU/TGHU/FXLU/LYPU/TCSU/HPCU/CSBU all missing |
| UI/PDF & tracking deps missing | `streamlit`, `reportlab`, `lap`, `scipy`, `easyocr`, `paddleocr` are not installed in the active `python3` (3.15.3); `.venv` currently has no `torch`/`ultralytics` |

**Root-cause summary:** the model was trained/evaluated on cropped panels, but is
deployed on full-yard frames. Most failures (false holes on trees/digits,
false rust on yellow decals, missed wide dents, missed mild rust) are
domain-gap + hard-negative problems first, model-size problems second.
Fix data/domain first, then model, then OCR, then pipeline speed.

---

## Phase 0 — Freeze a yard-domain benchmark (do this before touching the model)

_No improvement claim is trustworthy on the panel-crop `test/` split alone._

1. Build `data/yard_test/` from the 13 test videos: label sampled frames
   (the 11 no-human videos in `Work/container_damage_videos/no_human/` +
   the 2 presenter videos) with boxes for dent/hole/rust + empty labels
   for clean frames. Split **by video/container, never by frame** (frames
   from one video must not appear in both train and test — leakage).
2. Metrics to report, per domain (panel-test vs yard-test):
   - mAP@50 / mAP@50-95 per class, recall at fixed conf 0.25
   - **False positives per clean image** (trees/decals/digits/people)
   - OCR: valid-read rate per video (target ≥ 11/13), wrong-ID rate (must stay 0 — check digit must pass)
   - Runtime per video (s), split: detection / person-pass / OCR
3. Keep panel `test/` as a regression check only.

**Gate:** benchmark exists and reproduces today's numbers (0.334 / 0.130 / 0.312 / 0.561).

## Phase 1 — Data fixes (the pilot scrape already running feeds this)

Pilot batch in `Work/dataset_scrape/` (raw images only, 0 `.txt` labels; 28 clean yard `neg_empty_web*` already curated into `data/raw/scraped_clean_yard/`, and 23 real `rust_web*` staged in `data/to_label/rust/`). **Leakage rule:** `dataset_scrape/raw_candidates/*/vid_*` were extracted from the 13 test videos — keep any video used in `yard_test/` strictly out of `train/`. Scale-up targets, by observed failure:

| Priority | Data | Amount | Fixes |
|---|---|---|---|
| 1 | Full-container yard **negatives**: sky/trees/shadows, yellow "EMPTY ONLY" decals, forklift pockets, big black digits, people standing in yard | 150–250 imgs, empty labels | False hole (trees/digits) + false rust (yellow decals) |
| 2 | **Mild** rust, peeling paint, bottom-rail wear — white/brown/blue/red, incl. low-contrast on dark containers | 200–300 imgs | rust recall 0.147; Hyundai peeling & brown rail misses |
| 3 | Wide/medium dents on corrugated walls, corner posts, door frames, outdoor shadow | 150–250 imgs | dent recall 0.296 (close-crop bias) |
| 4 | True through-holes + **dark negatives** (open vents, forklift pockets, dark lettering, open doorways) | 100–150 holes + ~100 dark negs | hole recall 0.519 without dark-blob false positives |
| 5 | Vertical/tilted ISO ID full frames + tight ID crops (see Phase 4) | 200–300 ID labels | OCR UNREADABLE on TGSU4007180-type IDs |
| 6 | Scratch — **only after Phases 1–3 land** | 150–200 imgs | New 4th class; do not retrain 4-class until 3-class yard metrics are sane |

Labelling protocol (write it down before labelling, 1 page):
- `rust`: any oxidation/peeling exposing rust-coloured metal, incl. light streaks; yellow paint/decals are **not** rust.
- `dent`: visible deformation (crease/shadow discontinuity), wide shots included; flat shading alone is not a dent.
- `hole`: through-opening in container metal only; dark ≠ hole (vents/pockets/lettering = negative).
- Split by container identity; dedupe near-identical frames (perceptual hash) before splitting.

Also: add **person-present negatives** (people in frame, empty labels) so the
damage model itself learns to ignore people — this is what lets Phase 3
delete the COCO person pass.

**Gate:** pilot labelled → retrain (Phase 2) → yard-test false-positives/image drops measurably.

## Phase 2 — Model & training changes

1. **Bigger backbone A/B (6 GB VRAM realistic):** `yolo11n` → `yolo11s` at `imgsz=960` (`batch=4`). Keep `yolo11n` as baseline; pick by yard-test, not panel-test. *(Avoid `yolo11m` at `1280` unless tested for OOM/runtime on the 5.8 GB RTX 4050.)*
2. **Resolution & inference speed trade-off:** Stay at `imgsz=960` first (`yolo11s`); only add 2×2 tiled/SAHI inference if small distant defects are missed and runtime budget allows (5× passes per frame conflicts with `< 20s/video`).
3. **Class imbalance:** `hole` has 390 train boxes vs `dent` 1215 — oversample `hole`/`rust` image paths (repeat-factor sampling in `train` split) and keep `mosaic=1.0` with `close_mosaic=10`. *(Note: Ultralytics `copy_paste` requires segmentation polygon masks and does not apply to bbox-only detection.)*
4. **Hard-negative emphasis:** duplicated clean-yard negatives (trees,
   decals, digits, people, shadows) get extra weight via oversampling.
5. Train/val both reported on panel **and** yard splits; select checkpoint
   by yard mAP.

**Gate targets (yard-test, conf 0.25):** rust recall ≥ 0.35, dent recall ≥ 0.45,
hole recall ≥ 0.60, clean-frame FP/image < 0.1. (Targets to validate, not promises.)

## Phase 3 — Inference pipeline (`inspect_core.py`) speed + tracking

1. **Remove the COCO person pass** once Phase 1 person-negatives are trained
   in (keep it behind a `--person-filter` flag during transition). Saves one
   full YOLO pass per frame and stops deleting real damage behind people.
2. **Batch prediction:** `model.predict` per frame → batched calls
   (batch 8–16 frames). Load models once per process (already per-inspection).
3. **Tracking/dedupe under camera motion:** replace fixed IoU/centre thresholds with **shot-cut-aware motion-compensated matching** — detect hard video cuts first (histogram diff across YouTube edits), estimate 2D shift within continuous pans, shift previous boxes, then match by IoU/centre. *(Note: Ultralytics ByteTrack requires installing `lap` first, which is currently missing.)*
4. Keep stable-track rule (≥2 frames or conf ≥ 0.45) but evaluate it on the
   yard benchmark — it trades recall for precision; tune on data.

**Gate:** runtime per test video < 20s on the same hardware, no recall loss vs Phase 2 on yard-test.

## Phase 4 — OCR / ISO ID (`ocr_id.py`)

Current design (full-frame × 3 rotations × every frame) is both the accuracy
and speed problem. Invert it: **find the ID region first, OCR only the crop.**

1. **ID-region localisation:** try in order — (a) EasyOCR/PaddleOCR text
   detection boxes (they return rotated boxes; vertical text is handled),
   matched against ISO pattern; (b) if needed, a tiny YOLO `id_region`
   detector trained on Phase 1.5 crops (vertical/tilted/horizontal IDs).
2. **Crop-only OCR:** run the engine on the crop at 0° and the two
   90° rotations *of the crop* (cheap), plus deskew for tilted reads
   (APHU4501835-type). Keep check-digit validation — never emit an
   ID that fails it.
3. **Engine trial:** benchmark Tesseract vs EasyOCR (PyTorch-based; compatible with existing `torch 2.15`) vs PaddleOCR *(check Python 3.15 wheel availability before depending on PaddlePaddle)* on the 13-video ID frames (valid-read rate + wrong-read rate + ms/crop). Pick by data; expect Tesseract to lose on vertical/angled.
4. **Frame strategy:** OCR only sharp frames (existing Laplacian filter),
   stop early once one ID has ≥2 valid votes (configurable), cache result
   per video. Fixes the `_7_ErH0VZj4` vote_count=1 fragility and most of
   the 0°/90°/270° subprocess cost.
5. **BIC owners:** expand `BIC_OWNERS` from the official BIC register
   (top-volume prefixes first), verifying each code before adding —
   at minimum GSBU, TGHU, FXLU, LYPU, TCSU, HPCU, CSBU seen in test videos.
   Unknown prefix should display the code + check status, not just "Unknown".

**Gate:** valid read on ≥ 11/13 test videos, 0 wrong IDs, OCR time < 10% of pipeline runtime.

## Phase 5 — Productize (UI/PDF) + known limits

1. `pip install streamlit reportlab` into the **active `python3` environment that already has `torch` and `ultralytics`** (or rebuild `.venv` with all packages from `requirements.txt`); smoke-test `app.py` + PDF export.
2. Report must keep stating coverage limits honestly (already in
   `_build_report_dict`): unseen faces (far side/roof/underside), no dent
   depth in cm, severity is rule-based — keep, do not oversell.
3. Roof/underside: only the `wOix8Ta6XIU` clip covers these — treat as
   "supported if visible", not inspected-by-default.

## Execution order (dependencies)

```
Phase 0 benchmark ──► Phase 1 data (pilot scrape → label → scale)
                          │                          │
                          ▼                          ▼
                    Phase 2 retrain ──► Phase 3 pipeline (person-pass removal needs Phase 1 people-negatives)
                          │
                          └──► Phase 4 OCR (independent; can run in parallel with Phase 1/2)
Phase 5 UI/PDF: anytime (30 min), independent.
```

## What success looks like

- Yard-test: rust/dent/hole recalls at the Phase 2 gates, clean-yard FP/image < 0.1
- OCR valid on ≥ 11/13 videos, zero wrong IDs, BIC owner resolved for all test-video prefixes
- Video runtime < 20s/video; Streamlit + PDF working from a fresh venv install
- Limitations (coverage, dent depth) stated in every report — unchanged, by design
