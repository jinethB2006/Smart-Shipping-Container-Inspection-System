"""View training and evaluation results from the latest YOLO run."""

import argparse
import csv
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = BASE_DIR / "runs"


def find_latest_run(prefix: str, required_file: str) -> Path | None:
    candidates = [
        p for p in RUNS_DIR.glob(f"{prefix}*")
        if p.is_dir() and (p / required_file).exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def print_csv_summary(results_csv: Path) -> None:
    with results_csv.open(newline="") as f:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]

    if not rows:
        print("results.csv is empty.")
        return

    best_row = max(rows, key=lambda r: float(r["metrics/mAP50(B)"]))
    last_row = rows[-1]

    print(f"Total epochs trained : {last_row['epoch']}")
    print(
        f"Best epoch (by mAP50): Epoch {best_row['epoch']} | "
        f"P={float(best_row['metrics/precision(B)']):.3f}, "
        f"R={float(best_row['metrics/recall(B)']):.3f}, "
        f"mAP@50={float(best_row['metrics/mAP50(B)']):.3f}, "
        f"mAP@50-95={float(best_row['metrics/mAP50-95(B)']):.3f}"
    )
    print(
        f"Last epoch ({last_row['epoch']})     : "
        f"P={float(last_row['metrics/precision(B)']):.3f}, "
        f"R={float(last_row['metrics/recall(B)']):.3f}, "
        f"mAP@50={float(last_row['metrics/mAP50(B)']):.3f}, "
        f"mAP@50-95={float(last_row['metrics/mAP50-95(B)']):.3f}"
    )


def show_plots(train_dir: Path, eval_dir: Path | None, show_gui: bool) -> None:
    source_eval = eval_dir or train_dir
    panels = [
        ("Training Curves", train_dir / "results.png"),
        ("Confusion Matrix", source_eval / "confusion_matrix.png"),
        ("Ground Truth Labels", source_eval / "val_batch0_labels.jpg"),
        ("Model Predictions", source_eval / "val_batch0_pred.jpg"),
    ]

    available = [(title, path) for title, path in panels if path.exists()]
    if not available:
        print("No plot images found to display.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (title, path) in zip(axes.flat, panels):
        ax.axis("off")
        if path.exists():
            ax.imshow(Image.open(path))
            ax.set_title(title, fontsize=12, fontweight="bold")
        else:
            ax.set_title(f"{title} (missing)", fontsize=11)

    plt.tight_layout()
    out_img = RUNS_DIR / "summary_view.png"
    fig.savefig(out_img, dpi=150)
    print(f"Saved combined summary image: {out_img}")

    if show_gui:
        try:
            plt.show()
        except Exception as exc:
            print(f"Could not open GUI window ({exc}). Open {out_img} directly.")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="View YOLO training & evaluation results.")
    parser.add_argument("--no-gui", action="store_true", help="Save summary image without opening a window.")
    args = parser.parse_args()

    train_dir = find_latest_run("container_damage", "results.csv")
    if train_dir is None:
        raise FileNotFoundError(f"No completed training runs found in {RUNS_DIR}")

    eval_dir = find_latest_run("eval_test", "confusion_matrix.png")

    print(f"Latest training run : {train_dir}")
    print(f"Best weights        : {train_dir / 'weights' / 'best.pt'}")
    if eval_dir:
        print(f"Latest test eval    : {eval_dir}")
    print("-" * 60)
    print_csv_summary(train_dir / "results.csv")
    print("-" * 60)

    show_plots(train_dir, eval_dir, show_gui=not args.no_gui)


if __name__ == "__main__":
    main()
