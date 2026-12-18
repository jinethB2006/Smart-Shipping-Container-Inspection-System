"""Unified image and video container inspection pipeline (YOLO damage + ISO 6346 OCR)."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import cv2
import torch
from ultralytics import YOLO

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ocr_id import read_container_id_from_frame  # noqa: E402

RUNS_DIR = BASE_DIR / "runs"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs" / "inspections"

CLASS_WEIGHTS = {"hole": 3.0, "dent": 2.0, "rust": 2.0, "scratch": 1.0}
CLASS_MIN_CONF = {"hole": 0.40}  # Hole class has higher background FP sensitivity (vents/bolts/trees)
CLASS_COLORS = {"dent": (255, 140, 0), "hole": (255, 220, 0), "rust": (60, 100, 220), "scratch": (180, 90, 255)}
CATEGORY_DESC = {
    "U": "Freight container",
    "J": "Detachable freight container equipment",
    "Z": "Trailer / chassis",
}
BIC_OWNERS = {
    "MSCU": "Mediterranean Shipping Company (MSC)",
    "MEDU": "Mediterranean Shipping Company (MSC)",
    "MAEU": "Maersk Line",
    "MSKU": "Maersk Line",
    "MRKU": "Maersk Line",
    "CMAU": "CMA CGM",
    "CMDU": "CMA CGM",
    "COSU": "COSCO Shipping",
    "CSNU": "COSCO Shipping",
    "OOLU": "OOCL",
    "HLXU": "Hapag-Lloyd",
    "HLCU": "Hapag-Lloyd",
    "EGHU": "Evergreen Marine",
    "EISU": "Evergreen Marine",
    "TEMU": "Textainer",
    "TRLU": "Triton International",
}
ALL_SIDES = ["Doors End", "Front End", "Left Side", "Right Side", "Roof", "Underside"]
SEVERITY_ORDER = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}


def find_default_weights() -> Path:
    for preferred in ("best_yolo11s.pt", "best_yolo11n.pt", "best.pt"):
        p = MODELS_DIR / preferred
        if p.exists():
            return p
    candidates = list(RUNS_DIR.glob("**/weights/best.pt"))
    if not candidates:
        raise FileNotFoundError("No trained best.pt found in models/ or runs/. Run src/train.py first.")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def score_severity(class_name: str, area_ratio: float, confidence: float) -> tuple[float, str]:
    weight = CLASS_WEIGHTS.get(class_name.lower(), 1.5)
    score = weight * area_ratio * confidence
    if score >= 0.08:
        label = "HIGH"
    elif score >= 0.02:
        label = "MEDIUM"
    else:
        label = "LOW"
    # Weather-tightness rule: holes are at least MEDIUM
    if class_name.lower() == "hole" and label == "LOW":
        label = "MEDIUM"
    return round(score, 4), label


def decode_iso_details(ocr_results: list[dict]) -> dict:
    """Aggregate OCR reads across images/frames using valid ID voting."""
    valid_votes = Counter()
    raw_fallback = None
    size_type = None
    size_desc = None
    backend = ocr_results[0]["backend"] if ocr_results else "unknown"

    for res in ocr_results:
        if res["status"] == "VALID" and res["id"]:
            valid_votes[res["id"]] += 1
        if raw_fallback is None and res.get("best_raw"):
            raw_fallback = res["best_raw"]
        if size_type is None and res.get("size_type"):
            size_type = res["size_type"]
            size_desc = res.get("size_type_desc")

    if valid_votes:
        best_id, votes = valid_votes.most_common(1)[0]
        owner_prefix = best_id[:4]
        return {
            "id": best_id,
            "status": "VALID",
            "check_digit_passed": True,
            "vote_count": votes,
            "owner_code": best_id[:3],
            "owner_name": BIC_OWNERS.get(owner_prefix, "Unknown (not in local table)"),
            "category_code": best_id[3],
            "category_desc": CATEGORY_DESC.get(best_id[3], "Unknown"),
            "serial_number": best_id[4:10],
            "check_digit": best_id[10],
            "size_type_code": size_type or "Not detected",
            "size_type_desc": size_desc or "Unknown / not visible",
            "best_raw": raw_fallback or best_id,
            "backend": backend,
        }

    return {
        "id": None,
        "status": "UNREADABLE",
        "check_digit_passed": False,
        "vote_count": 0,
        "owner_code": "-",
        "owner_name": "Unknown",
        "category_code": "-",
        "category_desc": "-",
        "serial_number": "-",
        "check_digit": "-",
        "size_type_code": size_type or "Not detected",
        "size_type_desc": size_desc or "Unknown / not visible",
        "best_raw": raw_fallback,
        "backend": backend,
    }


def _box_iou(b1: list[float], b2: list[float]) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / max(a1 + a2 - inter, 1e-6)


def _center_dist(b1: list[float], b2: list[float]) -> float:
    cx1, cy1 = (b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2
    cx2, cy2 = (b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2
    return ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5


def _load_person_detector() -> YOLO | None:
    coco_weights = MODELS_DIR / "yolo11n.pt"
    return YOLO(str(coco_weights)) if coco_weights.exists() else None


def _overlaps_person(d_box: list[float], person_boxes: list[list[float]]) -> bool:
    cx = (d_box[0] + d_box[2]) / 2
    cy = (d_box[1] + d_box[3]) / 2
    d_area = max((d_box[2] - d_box[0]) * (d_box[3] - d_box[1]), 1e-6)
    for pb in person_boxes:
        if pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3]:
            return True
        inter = max(0.0, min(d_box[2], pb[2]) - max(d_box[0], pb[0])) * max(
            0.0, min(d_box[3], pb[3]) - max(d_box[1], pb[1])
        )
        if (inter / d_area) >= 0.35:
            return True
    return False


def _nms_dets(dets: list[dict], iou_thresh: float = 0.45) -> list[dict]:
    """Simple class-wise NMS to merge overlapping full-frame and tiled detections."""
    kept = []
    for det in sorted(dets, key=lambda d: d["conf"], reverse=True):
        if any(
            k["class_name"] == det["class_name"] and _box_iou(k["xyxy"], det["xyxy"]) >= iou_thresh
            for k in kept
        ):
            continue
        kept.append(det)
    return kept


def _predict_boxes(model: YOLO, img_bgr, conf_thresh: float, device, use_tiling: bool = False) -> list[dict]:
    """Run YOLO on full frame and optionally merge 2x2 overlapping tiles for small defects."""
    h, w = img_bgr.shape[:2]
    crops = [(0, 0, img_bgr)]
    if use_tiling and min(h, w) >= 480:
        tw, th = int(w * 0.58), int(h * 0.58)
        for ox in (0, w - tw):
            for oy in (0, h - th):
                crops.append((ox, oy, img_bgr[oy : oy + th, ox : ox + tw]))

    results = model.predict(
        source=[c[2] for c in crops], conf=conf_thresh, imgsz=960, device=device, verbose=False
    )
    raw_dets = []
    for (ox, oy, _), res in zip(crops, results):
        if res.boxes is None or len(res.boxes) == 0:
            continue
        for xyxy, cls_id, conf in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            cls_name = res.names[int(cls_id)]
            min_c = max(conf_thresh, CLASS_MIN_CONF.get(cls_name.lower(), 0.0))
            if float(conf) < min_c:
                continue
            raw_dets.append({
                "xyxy": [xyxy[0] + ox, xyxy[1] + oy, xyxy[2] + ox, xyxy[3] + oy],
                "class_name": cls_name,
                "conf": float(conf),
            })
    return _nms_dets(raw_dets) if use_tiling else raw_dets


def _filter_and_draw(img_bgr, raw_dets: list[dict], person_model: YOLO | None, device) -> tuple[list[dict], any]:
    person_boxes = []
    if person_model is not None:
        p_res = person_model.predict(source=img_bgr, classes=[0], conf=0.35, device=device, verbose=False)[0]
        if p_res.boxes is not None and len(p_res.boxes) > 0:
            person_boxes = p_res.boxes.xyxy.tolist()

    kept = [
        det for det in raw_dets
        if not (person_boxes and _overlaps_person(det["xyxy"], person_boxes))
    ]

    annotated = img_bgr.copy()
    for det in kept:
        x1, y1, x2, y2 = [int(round(v)) for v in det["xyxy"]]
        color = CLASS_COLORS.get(det["class_name"], (0, 200, 255))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        label = f"{det['class_name']} {det['conf']:.2f}"
        cv2.putText(annotated, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    return kept, annotated


def _extract_video_frames(video_path: Path, sample_fps: float = 1.5, max_frames: int = 45) -> tuple[list[dict], dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = round(total_frames / native_fps, 2) if total_frames > 0 else 0.0
    fps_step = max(1, int(round(native_fps / max(sample_fps, 0.25))))
    # If the video is long, widen the step so sampled frames cover the full video evenly
    if total_frames > 0 and (total_frames // fps_step) > max_frames:
        step = max(fps_step, total_frames // max_frames)
    else:
        step = fps_step

    raw_frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            raw_frames.append({"frame_idx": idx, "time_sec": round(idx / native_fps, 2), "bgr": frame, "sharpness": sharpness})
            if len(raw_frames) >= max_frames:
                break
        idx += 1
    cap.release()

    if not raw_frames:
        raise RuntimeError(f"No frames could be read from video: {video_path}")

    # Filter out very blurry frames while keeping at least half of sampled frames if all are soft
    kept = [f for f in raw_frames if f["sharpness"] >= 35.0]
    if len(kept) < min(3, len(raw_frames)):
        kept = sorted(raw_frames, key=lambda x: x["sharpness"], reverse=True)[: min(10, len(raw_frames))]
        kept.sort(key=lambda x: x["frame_idx"])

    meta = {
        "duration_sec": duration_sec,
        "native_fps": round(native_fps, 2),
        "frames_sampled": len(raw_frames),
        "frames_kept": len(kept),
    }
    return kept, meta


def _coverage_from_sides(selected_sides: list[str]) -> dict:
    inspected = []
    for s in selected_sides:
        if s and s != "Unspecified" and s not in inspected:
            inspected.append(s)
    not_inspected = [s for s in ALL_SIDES if s not in inspected]
    return {
        "inspected_sides": inspected if inspected else ["Visible side(s) (label unspecified)"],
        "not_inspected_sides": not_inspected,
    }


def _build_report_dict(
    input_names: list[str],
    input_type: str,
    weights_path: Path,
    conf_thresh: float,
    container_info: dict,
    findings: list[dict],
    evidence_images: list[dict],
    selected_sides: list[str],
    extra_meta: dict,
    out_dir: Path,
) -> dict:
    counts = Counter(f["class_name"] for f in findings)
    overall = "NONE"
    for f in findings:
        if SEVERITY_ORDER[f["severity_label"]] > SEVERITY_ORDER[overall]:
            overall = f["severity_label"]

    report = {
        "metadata": {
            "inspection_id": out_dir.name,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "input_type": input_type,
            "input_files": input_names,
            "model_weights": weights_path.name,
            "conf_threshold": conf_thresh,
            **extra_meta,
        },
        "container": container_info,
        "coverage": _coverage_from_sides(selected_sides),
        "summary": {
            "total_findings": len(findings),
            "counts_by_class": {
                "dent": counts.get("dent", 0),
                "hole": counts.get("hole", 0),
                "rust": counts.get("rust", 0),
            },
            "overall_severity": overall,
            "requires_human_review": overall == "HIGH" or container_info["status"] == "UNREADABLE",
        },
        "findings": findings,
        "evidence_images": evidence_images,
        "limitations": [
            "Automated 2D visual inspection only; dent depth and structural safety are not measured.",
            "Sides listed under Not Inspected were not shown in the input and may contain undetected damage.",
            "Severity ratings are rule-based estimates and do not replace a certified IICL/CSC survey.",
        ],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def inspect_images(
    image_paths: list[Path],
    sides: list[str] | None = None,
    weights_path: Path | None = None,
    conf_thresh: float = 0.25,
    use_tiling: bool = False,
) -> dict:
    """Analyze one or more uploaded container photos and return a structured report dict."""
    weights = weights_path or find_default_weights()
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    person_model = _load_person_detector()

    run_id = datetime.now().strftime("insp_%Y%m%d_%H%M%S")
    out_dir = OUTPUT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    sides = sides or ["Unspecified"] * len(image_paths)

    ocr_list = []
    findings = []
    evidence_images = []
    f_counter = 1

    for idx, (img_path, side) in enumerate(zip(image_paths, sides)):
        img_bgr = cv2.imread(str(img_path))
        h, w = img_bgr.shape[:2]
        img_area = float(max(h * w, 1))

        ocr_list.append(read_container_id_from_frame(img_bgr))

        raw_dets = _predict_boxes(model, img_bgr, conf_thresh, device, use_tiling=use_tiling)
        kept_dets, plotted = _filter_and_draw(img_bgr, raw_dets, person_model, device)
        ann_path = out_dir / f"annotated_{idx + 1}_{img_path.stem}.jpg"
        cv2.imwrite(str(ann_path), plotted)

        img_finding_count = 0
        for det in kept_dets:
            xyxy = det["xyxy"]
            cls_name = det["class_name"]
            conf = det["conf"]
            box_area = max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
            area_ratio = box_area / img_area
            sev_score, sev_label = score_severity(cls_name, area_ratio, conf)
            findings.append({
                "finding_id": f"F-{f_counter:03d}",
                "class_name": cls_name,
                "side": side,
                "source": img_path.name,
                "confidence": round(conf, 3),
                "area_percent": round(area_ratio * 100, 2),
                "severity_score": sev_score,
                "severity_label": sev_label,
                "evidence_image": str(ann_path),
            })
            f_counter += 1
            img_finding_count += 1

        evidence_images.append({
            "label": f"{img_path.name} ({side})",
            "path": str(ann_path),
            "detections": img_finding_count,
        })

    container_info = decode_iso_details(ocr_list)
    return _build_report_dict(
        input_names=[p.name for p in image_paths],
        input_type="images",
        weights_path=weights,
        conf_thresh=conf_thresh,
        container_info=container_info,
        findings=findings,
        evidence_images=evidence_images,
        selected_sides=sides,
        extra_meta={"images_count": len(image_paths)},
        out_dir=out_dir,
    )


def inspect_video(
    video_path: Path,
    side_label: str = "Unspecified",
    weights_path: Path | None = None,
    conf_thresh: float = 0.25,
    sample_fps: float = 1.5,
    use_tiling: bool = False,
) -> dict:
    """Analyze a container video: filter frames, vote ID, deduplicate detections, and report."""
    weights = weights_path or find_default_weights()
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    person_model = _load_person_detector()

    run_id = datetime.now().strftime("insp_%Y%m%d_%H%M%S")
    out_dir = OUTPUT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    frames, video_meta = _extract_video_frames(video_path, sample_fps=sample_fps)

    ocr_list = []
    active_tracks = []  # simple IoU/proximity clustering across consecutive frames

    for f_info in frames:
        bgr = f_info["bgr"]
        h, w = bgr.shape[:2]
        img_area = float(max(h * w, 1))

        ocr_list.append(read_container_id_from_frame(bgr))
        raw_dets = _predict_boxes(model, bgr, conf_thresh, device, use_tiling=use_tiling)
        kept_dets, plotted = _filter_and_draw(bgr, raw_dets, person_model, device)

        for det in kept_dets:
            xyxy = det["xyxy"]
            cls_name = det["class_name"]
            conf = det["conf"]
            norm_box = [xyxy[0] / w, xyxy[1] / h, xyxy[2] / w, xyxy[3] / h]
            box_area = max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]))
            area_ratio = box_area / img_area

            # Match against recent tracks of the same class
            matched = None
            for tr in active_tracks:
                if tr["class_name"] != cls_name:
                    continue
                if f_info["frame_idx"] - tr["last_frame_idx"] > 90:
                    continue
                if _box_iou(norm_box, tr["last_box"]) >= 0.20 or _center_dist(norm_box, tr["last_box"]) <= 0.14:
                    matched = tr
                    break

            if matched is None:
                active_tracks.append({
                    "class_name": cls_name,
                    "last_box": norm_box,
                    "last_frame_idx": f_info["frame_idx"],
                    "frames_seen": 1,
                    "best_conf": conf,
                    "best_area_ratio": area_ratio,
                    "best_time_sec": f_info["time_sec"],
                    "best_plotted": plotted,
                })
            else:
                matched["last_box"] = norm_box
                matched["last_frame_idx"] = f_info["frame_idx"]
                matched["frames_seen"] += 1
                if conf > matched["best_conf"]:
                    matched["best_conf"] = conf
                    matched["best_area_ratio"] = area_ratio
                    matched["best_time_sec"] = f_info["time_sec"]
                    matched["best_plotted"] = plotted

    # Keep tracks confirmed in >=2 frames or very high-confidence single frames
    stable_tracks = [tr for tr in active_tracks if tr["frames_seen"] >= 2 or tr["best_conf"] >= 0.65]

    findings = []
    evidence_images = []
    saved_times = {}

    for idx, tr in enumerate(stable_tracks, start=1):
        t_key = tr["best_time_sec"]
        if t_key not in saved_times:
            ann_path = out_dir / f"video_evidence_{len(saved_times) + 1}_t{t_key:.1f}s.jpg"
            cv2.imwrite(str(ann_path), tr["best_plotted"])
            saved_times[t_key] = str(ann_path)
            evidence_images.append({
                "label": f"Frame @ {t_key:.1f}s ({side_label})",
                "path": str(ann_path),
                "detections": 1,
            })
        else:
            for ev in evidence_images:
                if ev["path"] == saved_times[t_key]:
                    ev["detections"] += 1

        sev_score, sev_label = score_severity(tr["class_name"], tr["best_area_ratio"], tr["best_conf"])
        findings.append({
            "finding_id": f"F-{idx:03d}",
            "class_name": tr["class_name"],
            "side": side_label,
            "source": f"{video_path.name} @ {t_key:.1f}s (seen {tr['frames_seen']}x)",
            "confidence": round(tr["best_conf"], 3),
            "area_percent": round(tr["best_area_ratio"] * 100, 2),
            "severity_score": sev_score,
            "severity_label": sev_label,
            "evidence_image": saved_times[t_key],
        })

    # If zero defects found, still save 1 preview frame for the report
    if not evidence_images:
        ann_path = out_dir / "video_clean_preview.jpg"
        cv2.imwrite(str(ann_path), frames[0]["bgr"])
        evidence_images.append({
            "label": f"Preview @ {frames[0]['time_sec']:.1f}s ({side_label})",
            "path": str(ann_path),
            "detections": 0,
        })

    container_info = decode_iso_details(ocr_list)
    return _build_report_dict(
        input_names=[video_path.name],
        input_type="video",
        weights_path=weights,
        conf_thresh=conf_thresh,
        container_info=container_info,
        findings=findings,
        evidence_images=evidence_images,
        selected_sides=[side_label],
        extra_meta=video_meta,
        out_dir=out_dir,
    )
