"""Train, resume, and compare YOLO11n and YOLO11s on the container damage dataset."""

import argparse
from pathlib import Path
import shutil
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "data" / "processed"
DATA_YAML = DATASET_DIR / "data.yaml"
MODELS_DIR = BASE_DIR / "models"


def _evaluate_and_save(best_weights: Path, model_tag: str, device) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    saved_model_path = MODELS_DIR / f"best_{model_tag}.pt"
    shutil.copy2(best_weights, saved_model_path)
    shutil.copy2(best_weights, MODELS_DIR / "best.pt")

    best_model = YOLO(str(best_weights))
    val_m = best_model.val(
        data=str(DATA_YAML), split="val", device=device, workers=2,
        project=str(BASE_DIR / "runs"), name=f"eval_val_{model_tag}",
    )
    test_m = best_model.val(
        data=str(DATA_YAML), split="test", device=device, workers=2,
        project=str(BASE_DIR / "runs"), name=f"eval_test_{model_tag}",
    )

    return {
        "model": model_tag,
        "weights": saved_model_path,
        "val_map50": float(val_m.box.map50),
        "test_p": float(test_m.box.mp),
        "test_r": float(test_m.box.mr),
        "test_map50": float(test_m.box.map50),
        "test_map50_95": float(test_m.box.map),
    }


def train_one(model_tag: str, device, epochs: int, imgsz: int, batch: int) -> dict:
    base_weights = MODELS_DIR / f"{model_tag}.pt"
    model = YOLO(str(base_weights if base_weights.exists() else f"{model_tag}.pt"))

    results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        patience=20,
        close_mosaic=10,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=2,
        seed=0,
        project=str(BASE_DIR / "runs"),
        name=f"compare_{model_tag}_{imgsz}",
    )
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    return _evaluate_and_save(best_weights, model_tag, device)


def resume_run(ckpt_path: Path, device) -> dict:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = YOLO(str(ckpt_path))
    results = model.train(resume=True, device=device, workers=2)
    run_name = Path(results.save_dir).name
    model_tag = "yolo11s" if "yolo11s" in run_name else "yolo11n"
    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    return _evaluate_and_save(best_weights, model_tag, device)


def main():
    parser = argparse.ArgumentParser(description="Train, resume, or compare YOLO11n and YOLO11s.")
    parser.add_argument("--model", choices=["yolo11n", "yolo11s", "both"], default="both")
    parser.add_argument("--resume", type=Path, default=None, help="Path to weights/last.pt to resume training")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    if not DATA_YAML.exists() or not (DATASET_DIR / "train" / "images").exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at: {DATASET_DIR}\n"
            "Run 'python3 src/prepare_data.py' first."
        )

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {'GPU (CUDA)' if device == 0 else 'CPU'}")

    if args.resume is not None:
        print(f"\n=== Resuming from {args.resume} ===")
        summaries = [resume_run(args.resume, device)]
    else:
        targets = ["yolo11n", "yolo11s"] if args.model == "both" else [args.model]
        summaries = []
        for tag in targets:
            print(f"\n=== Training {tag} (imgsz={args.imgsz}, batch={args.batch}, epochs={args.epochs}) ===")
            summaries.append(train_one(tag, device, args.epochs, args.imgsz, args.batch))

    print("\n=== Model Comparison Summary (Held-Out Test Split) ===")
    for s in summaries:
        print(
            f"{s['model']:8s} | P={s['test_p']:.3f} R={s['test_r']:.3f} "
            f"mAP@50={s['test_map50']:.3f} mAP@50-95={s['test_map50_95']:.3f} | {s['weights']}"
        )


if __name__ == "__main__":
    main()
