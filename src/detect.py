"""Simple YOLO inference script to test your trained container damage model."""

import argparse
from collections import Counter
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / "runs"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_latest_weights() -> Path:
    candidates = list(RUNS_DIR.glob("container_damage*/weights/best.pt"))
    if (MODELS_DIR / "best.pt").exists():
        candidates.append(MODELS_DIR / "best.pt")
    if not candidates:
        raise FileNotFoundError(
            f"No trained best.pt found in {MODELS_DIR} or {RUNS_DIR}. "
            "Run 'python3 src/train.py' first."
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def collect_images(source: Path | None) -> list[Path]:
    if source is None:
        # Default: pick up to 3 damaged + 3 clean images from the held-out test split
        test_dir = BASE_DIR / "data" / "processed" / "test" / "images"
        if not test_dir.exists():
            raise FileNotFoundError("Pass an image/folder path, e.g. 'python3 src/detect.py photo.jpg'")
        all_imgs = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        damaged = [p for p in all_imgs if not p.name.startswith("clean_")][:3]
        clean = [p for p in all_imgs if p.name.startswith("clean_")][:3]
        return damaged + clean

    if source.is_file():
        return [source]
    if source.is_dir():
        imgs = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not imgs:
            raise FileNotFoundError(f"No images found in folder: {source}")
        return imgs
    raise FileNotFoundError(f"Input not found: {source}")


def main():
    parser = argparse.ArgumentParser(description="Detect container damage on images.")
    parser.add_argument("source", nargs="?", default=None, help="Image file or folder (default: 6 test images)")
    parser.add_argument("--weights", type=Path, default=None, help="Path to best.pt (default: latest model)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--show", action="store_true", help="Display annotated results in a window")
    args = parser.parse_args()

    weights = args.weights or find_latest_weights()
    images = collect_images(Path(args.source) if args.source else None)

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Model : {weights}")
    print(f"Conf  : {args.conf}")
    print(f"Saving annotated images to: {OUTPUT_DIR}\n")

    annotated_for_grid = []
    results = model.predict(source=[str(p) for p in images], conf=args.conf, device=device, verbose=False)

    for img_path, r in zip(images, results):
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            summary = "No damage detected"
        else:
            counts = Counter()
            details = []
            for cls_id, conf in zip(boxes.cls.tolist(), boxes.conf.tolist()):
                name = r.names[int(cls_id)]
                counts[name] += 1
                details.append(f"{name} ({conf:.2f})")
            summary = f"{len(boxes)} detections [{dict(counts)}]: " + ", ".join(details)

        print(f"{img_path.name:24s} -> {summary}")

        plotted_bgr = r.plot()
        out_path = OUTPUT_DIR / f"pred_{img_path.name}"
        cv2.imwrite(str(out_path), plotted_bgr)
        annotated_for_grid.append((img_path.name, cv2.cvtColor(plotted_bgr, cv2.COLOR_BGR2RGB)))

    if args.show and annotated_for_grid:
        cols = min(3, len(annotated_for_grid))
        rows = (len(annotated_for_grid) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (name, rgb) in zip(axes.flat, annotated_for_grid):
            ax.imshow(rgb)
            ax.set_title(name, fontsize=10)
        plt.tight_layout()
        plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
