# Smart Shipping Container Inspection System: Project Plan

**Type:** Deep learning course project (demo and report)
**Data:** Public online datasets only; demo runs on a pre-recorded video
**Duration:** 12 weeks (10 weeks of build, 2 weeks of buffer)
**Status of prior experience:** YOLO and OCR already tried

---

## 1. Summary

The system takes a video (or photos) of a shipping container and produces an inspection report. It does three things:

1. **Reads the container ID.** It finds the painted ISO 6346 code, reads it with OCR and validates it with the check digit.
2. **Detects visible damage.** It finds dents, rust, holes and scratches, and highlights them on the image.
3. **Generates a report.** The PDF lists the ID, container type, damage found per side, severity estimates, annotated evidence images and stated limitations.

### What changed from the first idea

| Original idea | Corrected version | Why |
|---|---|---|
| Scan a barcode or engraved ID | Read the painted ISO 6346 code with OCR | Containers carry painted or stencilled codes, not barcodes |
| Scan "all around" | Inspect the sides that appear in the video and say which sides were seen | A single video rarely shows all six faces |
| Live demo | Video processing demo, presented honestly as such | No real container access |
| Compare with previous inspection | Moved to future scope | Needs two inspections of one container, which online data cannot give |
| Severity from one photo | Rule-based estimate, labelled as an estimate | One 2D image cannot measure dent depth |

---

## 2. Scope

### In scope
- Container ID detection, OCR and check-digit validation
- Container size/type code decoding (for example `22G1`, `45G1`)
- Damage detection: **dent, rust, hole, scratch**
- Image and video input
- Multi-frame aggregation so the same damage is counted once
- Rule-based severity estimate
- PDF inspection report and a simple web interface
- Evaluation with an ablation study

### Out of scope (state this in the report)
- Roof, underside and interior inspection
- Measuring dent depth or structural safety
- Replacing a certified human surveyor
- Real-time performance on port hardware
- Comparing two inspections of the same container

---

## 3. Success criteria

These are goals to aim for, not promises. Report the real numbers either way.

| Area | Goal |
|---|---|
| Damage detection | mAP@50 reported per class on a held-out test set that has no duplicates of training images |
| False positives | Low detections on clean containers (measured on a clean-image set) |
| ID reading | At least 80% exact full-number match on the demo and test videos after frame voting |
| Check digit | Every number shown as valid has passed the check digit; failures shown as "unreadable" |
| Counting | Predicted defect count on test videos within a small error of the manual count |
| Demo | Runs end to end from video upload to PDF, with a pre-computed backup |
| Report | Methods, results, ablation, failure cases and limitations all documented |

**Definition of done:** the demo video goes in and a correct, honest PDF report comes out, and the written report explains every number in it.

---

## 4. System architecture

```
Input (video or photos)
        |
        v
[1] Frame extraction + quality filter (blur, brightness)
        |
        +--------------------------+
        |                          |
        v                          v
[2] ID pipeline              [3] Damage pipeline
  - find ID text region        - YOLO detector (dent/rust/hole/scratch)
  - PaddleOCR                  - confidence threshold + NMS
  - fix O/0, I/1, S/5, B/8     - map boxes to container-relative coordinates
  - check-digit validation     - cluster the same damage across frames
  - vote across frames
        |                          |
        v                          v
[4] Container details        [5] Severity estimate (rule-based)
  - owner code, size, type         |
        |                          |
        +------------+-------------+
                     v
        [6] Report generator (PDF with annotated images)
                     |
                     v
        [7] Streamlit interface
```

---

## 5. Timeline

| Weeks | Phase | Main output |
|---|---|---|
| 1 | Phase 0: Setup and demo video | Repo, environment, demo video chosen and locked |
| 2–3 | Phase 1: Data | Clean, deduplicated, relabelled dataset |
| 4–5 | Phase 2: Damage detector | Trained model, per-class results |
| 5–6 | Phase 3: ID reading | OCR pipeline with check-digit validation |
| 7 | Phase 4: Video pipeline | Frame selection, aggregation, de-duplication of counts |
| 8 | Phase 5: Severity and report | PDF generator |
| 9 | Phase 6: Interface | Streamlit app |
| 10 | Phase 7: Evaluation | Metrics, ablation, failure analysis |
| 11 | Phase 8: Writing | Report and slides |
| 12 | Buffer | Fixes, rehearsal, backup demo |

**Early checkpoint:** by the end of week 1, a rough YOLO + OCR baseline must run on the demo video, even if poorly. Everything after that is improvement, not discovery.

---

## 6. Phase 0: Setup and demo video (Week 1)

### Procedure
1. Create the Git repository with this folder structure:

```
container-inspection/
  data/
    raw/            # untouched downloads, one folder per source
    processed/      # cleaned and relabelled
    splits/         # train/val/test lists
  videos/
    demo/           # demo video (never used for training)
    test/           # extra test clips
  models/
  src/
    data_prep/
    detection/
    ocr/
    video/
    report/
    app/
  notebooks/
  reports/
  docs/
    data_log.md     # sources, licences, dates
    experiments.md  # every training run
  plan.md
```

2. Set up a Python environment with: PyTorch (CUDA), Ultralytics, PaddleOCR, OpenCV, NumPy, pandas, ReportLab, Streamlit, imagehash, Pillow.
3. **Find and lock the demo video this week.** It should:
   - show one container clearly with a readable ID,
   - show visible damage on at least one side,
   - have steady camera movement and reasonable lighting,
   - have a licence or permission you can cite.
4. Choose 3 to 5 more test clips if possible. Keep all of them out of training, permanently.
5. Run the rough baseline (stock YOLO + PaddleOCR) on the demo video and save the result. This is your "before" in the ablation.
6. Start `docs/data_log.md` and `docs/experiments.md`.

### Exit criteria
Demo video chosen, baseline output saved, repo and logs created.

---

## 7. Phase 1: Data (Weeks 2–3)

### 7.1 Candidate sources (verify each licence before use)

| Source | Notes |
|---|---|
| IEEE DataPort, Container_Dataset | About 2,347 port images with 4,692 defect instances across six types; scratch is rare (about 138 instances). Access may need a subscription |
| Roboflow Universe, RoboCount container defect detection | Listed as CC BY 4.0 |
| Roboflow Universe, latech2 container-damages | Dent, hole, rust, scratch and deframe labels |
| Your own collected ID images | For OCR testing and any ID-region labelling |

Record in `docs/data_log.md` for each source: URL, download date, licence, image count, original classes, and any known problems.

### 7.2 Procedure

1. **Download** each source into `data/raw/<source_name>/` and never edit these files.
2. **Convert** all labels to one format (YOLO txt: class, x_center, y_center, width, height, all normalised).
3. **Map classes** to the four target classes in a single table:

   | Target class | Source labels that map to it |
   |---|---|
   | dent | dent, dented, major/minor dent variants |
   | rust | rust, rusty, corrosion |
   | hole | hole, puncture |
   | scratch | scratch |
   | dropped | deframe or any class that does not fit (decide, then document) |

   Open 20 images per class and check that the mapped labels match what you actually see.
4. **Remove duplicates.** Compute a perceptual hash (for example `imagehash.phash`) for every image. Group images whose hashes are very close. Keep one image per group. This also catches augmented copies exported by Roboflow.
5. **Split before augmenting.**
   - Split by *source image group*, not by file, so near-copies never cross splits.
   - Suggested split: 70% train, 15% validation, 15% test.
   - If a source has container identity or location metadata, split by that too.
6. **Add negatives.** Include clean, dirty and shadowed container images with empty label files (about 10 to 15% of the training set).
7. **Check class balance.** Count instances per class per split. If scratch is very rare, plan for it to be reported as "experimental" rather than forcing it.
8. **Fix label quality.** Sample 100 boxes at random and check them. Remove or fix obvious errors such as boxes covering the whole container.
9. **Augment the training set only:** brightness/contrast, slight blur, small rotation, scale, horizontal flip. Do not flip images where text matters for OCR training.
10. **Build the video-domain set.** Extract about 50 frames from your *test* videos, label them by hand, and use them only for final evaluation.

### Exit criteria
`data/processed` and `data/splits` exist, the data log is complete, a leakage check (zero shared hashes between train and test) passes, and class counts are recorded.

---

## 8. Phase 2: Damage detector (Weeks 4–5)

### Procedure

1. **Start simple.** Train a small YOLO model (nano or small) from pretrained weights. Example command:

```bash
yolo detect train data=data/processed/data.yaml model=yolo11s.pt imgsz=960 epochs=100 batch=8 seed=0 name=exp01_baseline
```

   If you run out of GPU memory on the 6 GB card, lower `batch` or use the nano model. Run these on your machine; results depend on your data.

2. **Log every run** in `docs/experiments.md`: date, model, image size, epochs, augmentation, metrics, notes.
3. **Handle small damage.** Try a larger image size, or tile the image into overlapping crops (SAHI-style) at inference time.
4. **Tune.** Change one thing at a time:
   - image size (640 vs 960),
   - model size (nano vs small),
   - augmentation strength,
   - class weights or oversampling for scratch,
   - confidence and NMS thresholds on the validation set.
5. **Evaluate on the held-out test set:** mAP@50, mAP@50–95, precision and recall per class, confusion matrix.
6. **Test on clean images:** count false detections per clean image.
7. **Look at failures.** Save 30 images each of false positives and false negatives. Note patterns (shadows, dirt, paint patches, stickers, small damage).
8. **Choose the operating threshold** from the validation set and keep it fixed afterwards.

### Optional upgrade
If you have time, create masks with a segmentation model (for example SAM prompted by your boxes) to highlight damaged regions more precisely. Treat this as a bonus. Boxes are enough for the core system.

### Exit criteria
A frozen model file, per-class results, and a failure analysis written up.

---

## 9. Phase 3: ID reading (Weeks 5–6)

### 9.1 Know the format

An ISO 6346 container number is 11 characters:

| Part | Format | Example |
|---|---|---|
| Owner code | 3 letters | `CSQ` |
| Equipment category | 1 letter (`U`, `J` or `Z`) | `U` |
| Serial number | 6 digits | `305438` |
| Check digit | 1 digit | `3` |

A size/type code such as `22G1` is usually painted below or beside the number.

### 9.2 Procedure

1. **Locate the ID region.**
   - First try PaddleOCR's text detection on the whole frame and keep text that matches the pattern loosely.
   - If detection is unreliable, label about 200 to 300 ID regions from your own frames and train a small YOLO "id_text" detector.
2. **Read** each region with PaddleOCR. Try the crop at several scales. IDs may be horizontal or vertical, and may be split across lines.
3. **Correct by position.** Apply character rules before validation:
   - positions 1–4 must be letters: convert `0→O`, `1→I`, `5→S`, `8→B`;
   - positions 5–11 must be digits: convert `O→0`, `I→1`, `S→5`, `B→8`;
   - position 4 must be `U`, `J` or `Z`.
4. **Validate with the check digit** (algorithm and tested code in Appendix A). Accept a number only if it passes.
5. **Vote across frames.** Read the ID in many frames, discard those that fail validation, and pick the most common valid result. If none is valid, the report says **"ID unreadable"** and shows the best raw reading as unverified.
6. **Decode details.**
   - Size/type code: build a small table (for example `22G1` = 20 ft general purpose, `45G1` = 40 ft high cube).
   - Owner: look up the 3-letter owner code in a small local table. If it is missing, show "unknown". Do not guess.
7. **Evaluate** with exact-match accuracy at the frame level and at the video level (after voting), and the check-digit pass rate.

### Benchmark note
You may compare against a third-party reader for reference, but check its licence first. Some are proprietary or non-commercial only.

### Exit criteria
A function that takes frames and returns a validated ID (or "unreadable"), with measured accuracy.

---

## 10. Phase 4: Video pipeline (Week 7)

This is the phase most likely to hide problems. Build it carefully.

### Procedure

1. **Sample frames** (for example 2 to 5 per second).
2. **Filter bad frames:** drop frames below a blur threshold (variance of Laplacian) or with extreme brightness.
3. **Run both pipelines** on the kept frames.
4. **Avoid double counting damage.** Camera movement makes simple tracking unreliable, so use both:
   - **Tracking:** run a tracker (ByteTrack in Ultralytics) and keep a track only if it appears in several frames.
   - **Position clustering:** convert each box to coordinates relative to the container side it sits on, then merge detections of the same class that land close together across frames.
   - Count each merged cluster **once**, and keep the highest-confidence frame as its evidence image.
5. **Assign sides.**
   - Version 1: you tag each clip or video segment with its side (for example "left side", "doors end") in a small config file.
   - If doors or the ID are visible, label that segment "doors end".
   - Optional later: train a simple side classifier.
6. **Record coverage.** The report lists which sides were inspected. Sides not seen are marked **"not inspected"**, never "no damage".
7. **Be honest about the demo.** Describe it as "video processing" rather than "live inspection".

### Exit criteria
On the demo video, the pipeline produces one validated ID, a de-duplicated damage list, evidence images and a side coverage list. Compare the defect count with your manual count.

---

## 11. Phase 5: Severity and report (Week 8)

### 11.1 Severity estimate (rule-based)

For each merged damage cluster:

```
score = class_weight x relative_area x confidence
```

| Class | Weight |
|---|---|
| hole | 3 |
| dent | 2 |
| rust | 2 |
| scratch | 1 |

`relative_area` is the box area divided by the area of the visible container side. Convert the score to **Low / Medium / High** with thresholds you choose and publish. Label the result as an automated estimate. A human must confirm anything rated High.

If you want to align with real practice, check the container industry inspection and repair guidelines (for example IICL publications; verify the current edition) and note how your classes relate to them. Do not claim compliance.

### 11.2 Report contents

1. Title, inspection date and time, input file name
2. Container number, validity status (valid / unreadable), size/type, owner (or "unknown")
3. Sides inspected and sides not inspected
4. Summary table: count of each damage class, overall severity
5. Per-side findings with annotated images
6. Detail table: ID of finding, class, side, confidence, severity, evidence image
7. Method and model version
8. **Limitations and disclaimer**, including: visible damage only, no depth measurement, estimate only, not a certified survey

### 11.3 Procedure
- Use ReportLab (or similar) to generate the PDF from a structured results file (JSON).
- Save the JSON next to the PDF so results can be checked.
- Test with at least three cases: damaged container, clean container, unreadable ID.

### Exit criteria
A PDF generated automatically for all three test cases.

---

## 12. Phase 6: Interface (Week 9)

### Procedure
1. Build a Streamlit app with: upload (video or images), optional side tags, a progress bar, results view, and a PDF download button.
2. Show the annotated frames, the validated ID, and the sides inspected.
3. Add a **"Load demo result"** button that shows pre-computed outputs, as the backup if live processing fails.
4. Test on your laptop with the demo video from a clean start.

### Exit criteria
Someone else can run the demo from the instructions in the README.

---

## 13. Phase 7: Evaluation (Week 10)

### 13.1 Test sets

| Set | Use |
|---|---|
| Held-out image test split | Damage detection metrics |
| Clean-image set | False positives |
| Hand-labelled video frames | Domain gap check |
| Test and demo videos | OCR and counting |

### 13.2 Metrics

- **Detection:** mAP@50, mAP@50–95, per-class precision and recall, confusion matrix
- **False positives:** detections per clean image
- **OCR:** exact-match accuracy per frame and per video (after voting), check-digit pass rate
- **Counting:** predicted vs manual defect count per video
- **Speed:** seconds per video and frames per second on your GPU

### 13.3 Ablation study (your main contribution)

| Variant | What it uses |
|---|---|
| A | Single frame, stock detector and OCR (the week 1 baseline) |
| B | A + trained detector |
| C | B + frame quality filter |
| D | C + multi-frame ID voting with check digit |
| E | D + de-duplicated damage counting |

Report each metric for each variant. This shows exactly which of your ideas helped.

### 13.4 Failure analysis
Collect the worst cases (shadows read as holes, flickering IDs, missed scratches) and explain each one. Honest failure cases strengthen the report.

---

## 14. Phase 8: Writing and presentation (Weeks 11–12)

### Report outline
1. Introduction and problem
2. Related work (container inspection, defect detection, OCR)
3. Datasets (sources, licences, cleaning, splits, leakage checks)
4. Methods (detector, OCR and validation, video aggregation, severity, report)
5. Experiments and results (tables, ablation)
6. Failure analysis and limitations
7. Future work
8. References and data licences

### Demo plan
- Rehearse at least three times on the machine you will present on.
- Have a pre-recorded screen capture and pre-computed results as backups.
- Prepare to explain: why OCR and not a barcode, why a check digit, why count each damage once, why the severity is an estimate.

---

## 15. Risk register

| # | Risk | How it would show up | Prevention | If it happens |
|---|---|---|---|---|
| 1 | Data leakage | Very high test accuracy | Hash-based dedup, split by group before augmenting | Re-split and retrain; report corrected numbers |
| 2 | Label inconsistency | Confused classes, odd confusion matrix | Class mapping table, manual spot checks | Relabel or merge classes |
| 3 | Rare scratch class | Low scratch recall | Per-class reporting, oversampling | Mark scratch as experimental |
| 4 | False positives on shadows and dirt | Many detections on clean containers | Add negative images, test on clean set | Raise threshold, add negatives |
| 5 | Domain gap (photos vs video) | Good test mAP, poor video results | Hand-label video frames, test early | Add video-like augmentation, fine-tune on extra frames |
| 6 | Double counting across frames | Dozens of defects for one container | Tracking plus position clustering | Tighten merge radius |
| 7 | Flickering ID | Different numbers in different frames | Position-based correction, check digit, voting | Show "unreadable" |
| 8 | Video lacks all sides | Missing sides in the report | Coverage list, honest wording | Use multiple clips or photos |
| 9 | No demo video found | Late-stage scramble | Lock the video in week 1 | Use image sequence demo and state it |
| 10 | Licence problems | Cannot publish or cite data | Data log with licences from day 1 | Replace the source |
| 11 | Overclaiming | Examiner challenges "live" or "structural" claims | Careful wording in report and slides | Reword and add limitations |
| 12 | GPU limits (6 GB) | Out-of-memory errors | Small model, smaller batch, tiling | Lower image size |
| 13 | Weak novelty | "Just YOLO plus OCR" | Ablation, voting, de-duplication, coverage logic | Emphasise the pipeline contribution |

### Early warning checklist

- [ ] Demo video locked by end of week 1
- [ ] Data log with licences started in week 1
- [ ] Duplicate check run before the first serious training run
- [ ] Baseline tested on video frames by week 3
- [ ] Clean-image false positives measured before week 6
- [ ] OCR tested on blurred and angled frames before week 7
- [ ] Count check against manual count before week 8

---

## 16. Resources

### Hardware
- Laptop with an RTX 4050 (6 GB VRAM) for training and inference
- Phone (optional) for collecting extra ID images

### Software
- Python, PyTorch, Ultralytics YOLO (note: AGPL-3.0 licence, mention it in your report)
- PaddleOCR, OpenCV, imagehash, Pillow, NumPy, pandas
- ReportLab (PDF), Streamlit (interface)
- Roboflow or CVAT (labelling)
- Git for version control

### Knowledge to review
- ISO 6346 container identification and size/type codes
- Object detection metrics (mAP, precision, recall)
- Multi-object tracking basics (ByteTrack)
- Container inspection terminology and damage categories

---

## 17. Deliverables checklist

- [ ] Source code in the repository with a README
- [ ] `docs/data_log.md` (sources and licences)
- [ ] `docs/experiments.md` (all runs)
- [ ] Trained model file and class mapping
- [ ] Evaluation results and ablation table
- [ ] Sample inspection reports (damaged, clean, unreadable ID)
- [ ] Streamlit demo plus backup results
- [ ] Project report
- [ ] Presentation slides
- [ ] Demo video rights note

---

## 18. Future scope

- Compare two inspections of the same container and flag only new damage
- Segmentation masks for exact damage outlines
- Roof, underside and interior inspection
- Automatic side recognition
- Real-time processing on edge hardware
- Estimating damage size in centimetres using a known container dimension as a reference

---

## Appendix A: ISO 6346 check-digit validation

Letters have values starting at A=10 with multiples of 11 skipped. Each of the first 10 characters is multiplied by 2 to the power of its position (0 to 9), summed, divided by 11, and the remainder (with 10 treated as 0) must equal the last digit.

```python
import re

def letter_values():
    vals, n = {}, 10
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if n % 11 == 0:
            n += 1
        vals[ch] = n
        n += 1
    return vals

LV = letter_values()

def check_digit(code10: str) -> int:
    """code10 = 4 letters + 6 digits (owner, category, serial)."""
    total = 0
    for i, ch in enumerate(code10):
        v = LV[ch] if ch.isalpha() else int(ch)
        total += v * (2 ** i)
    return (total % 11) % 10

def is_valid(code: str) -> bool:
    code = code.replace(" ", "").upper()
    if not re.fullmatch(r"[A-Z]{3}[UJZ]\d{7}", code):
        return False
    return check_digit(code[:10]) == int(code[10])

for c in ["CSQU3054383", "CSQU3054384", "MSKU0000000"]:
    print(c, "->", "VALID" if is_valid(c) else "INVALID", "| expected check digit:", check_digit(c[:10]))
```

**Actual output:**

```
CSQU3054383 -> VALID | expected check digit: 3
CSQU3054384 -> INVALID | expected check digit: 3
MSKU0000000 -> INVALID | expected check digit: 6
```

The second line shows a one-digit OCR error being caught. This is why the check digit protects the report from wrong IDs.

## Appendix B: Example report summary block

```
INSPECTION REPORT
Container ID:     CSQU 305438 3   (check digit: VALID)
Size / type:      (from type code)
Owner:            unknown (not in local table)
Sides inspected:  Left side, Doors end
Not inspected:    Right side, Roof, Underside

Findings:   Dent x2   Rust x1   Hole x0   Scratch x1
Overall:    MEDIUM (automated estimate; confirm with a human surveyor)

Limitations: visible damage only; no depth measurement; not a certified survey.
```

The values above are illustrative and show the layout only. Real values come from your pipeline.
