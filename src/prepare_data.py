"""Prepare a clean, leak-free YOLO dataset from ./data/raw into ./data/processed."""

import hashlib
import random
import re
import shutil
from collections import Counter
from pathlib import Path
import cv2

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"

SEED = 42
MAX_CLEAN_NEGATIVES = 250  # ~33% clean images from d1_bbox_nodmg to cut false positives


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clip_yolo_lines(lines: list[str]) -> list[str]:
    """Clamp YOLO normalized boxes to [0, 1] bounds and drop degenerate boxes."""
    cleaned = []
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = max(0.0, min(1.0, cx - bw / 2.0))
        y1 = max(0.0, min(1.0, cy - bh / 2.0))
        x2 = max(0.0, min(1.0, cx + bw / 2.0))
        y2 = max(0.0, min(1.0, cy + bh / 2.0))
        nw, nh = x2 - x1, y2 - y1
        if nw <= 0.002 or nh <= 0.002:
            continue
        ncx, ncy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        cleaned.append(f"{cls_id} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")
    return cleaned


def collect_samples():
    seen_hashes = set()
    damaged = []
    clean = []

    # 1. Guztavu d1_bbox_mc: 0=dent, 1=hole, 2=rust
    mc_dir = RAW_DIR / "d1_bbox_mc"
    for img in sorted((mc_dir / "images").glob("*")):
        h = file_sha256(img)
        if h in seen_hashes:
            continue
        lbl = mc_dir / "labels" / f"{img.stem}.txt"
        if not lbl.exists():
            continue
        lines = [l.strip() for l in lbl.read_text().splitlines() if l.strip()]
        if not lines:
            continue
        seen_hashes.add(h)
        damaged.append((img, lines, f"mc_{img.stem}{img.suffix}"))

    # 2. Container Damage Dataset: keep only unaugmented base images (digits only)
    #    and keep classes 0=Dent, 1=Hole (drop 2=Deframe to avoid mixing with Rust).
    cdd_dir = RAW_DIR / "Container Damage Dataset"
    for split in ["train", "valid", "test"]:
        for img in sorted((cdd_dir / split / "images").glob("*")):
            if not re.fullmatch(r"\d+", img.stem):
                continue  # skip cc_, fh_, fv_, etc. augmented copies
            h = file_sha256(img)
            if h in seen_hashes:
                continue
            lbl = cdd_dir / split / "labels" / f"{img.stem}.txt"
            if not lbl.exists():
                continue
            kept_lines = [
                l.strip()
                for l in lbl.read_text().splitlines()
                if l.strip() and l.strip().split()[0] in {"0", "1"}
            ]
            if not kept_lines:
                continue  # skip Deframe-only images
            seen_hashes.add(h)
            damaged.append((img, kept_lines, f"cdd_{img.stem}{img.suffix.lower()}"))

    # 2b. Newly labelled scraped positives (scraped_labelled): 0=dent, 1=hole, 2=rust
    sl_dir = RAW_DIR / "scraped_labelled"
    if (sl_dir / "images").exists():
        for img in sorted((sl_dir / "images").glob("*")):
            h = file_sha256(img)
            if h in seen_hashes:
                continue
            lbl = sl_dir / "labels" / f"{img.stem}.txt"
            if not lbl.exists():
                continue
            lines = [l.strip() for l in lbl.read_text().splitlines() if l.strip()]
            if not lines:
                continue
            seen_hashes.add(h)
            damaged.append((img, lines, f"scr_{img.stem}{img.suffix.lower()}"))

    # 3. Clean container negatives (d1_bbox_nodmg): deduplicate & sample
    nodmg_dir = RAW_DIR / "d1_bbox_nodmg"
    for img in sorted((nodmg_dir / "images").glob("*")):
        h = file_sha256(img)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        clean.append((img, [], f"clean_{img.stem}{img.suffix.lower()}"))

    # 4. Curated outdoor container/yard, dark, & hard negatives (trees/reefers/decals)
    yard_clean = []
    for folder_name, prefix in [
        ("scraped_clean_yard", "clean_yard"),
        ("scraped_dark_negatives", "clean_dark"),
        ("scraped_hard_negatives", "clean_hard"),
    ]:
        extra_dir = RAW_DIR / folder_name / "images"
        if extra_dir.exists():
            for img in sorted(extra_dir.glob("*")):
                h = file_sha256(img)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                yard_clean.append((img, [], f"{prefix}_{img.stem}{img.suffix.lower()}"))

    rng = random.Random(SEED)
    rng.shuffle(damaged)
    rng.shuffle(clean)
    rng.shuffle(yard_clean)
    clean = clean[:MAX_CLEAN_NEGATIVES] + yard_clean
    rng.shuffle(clean)

    return damaged, clean


def split_items(items):
    n = len(items)
    n_train = int(0.70 * n)
    n_valid = int(0.15 * n)
    return {
        "train": items[:n_train],
        "valid": items[n_train : n_train + n_valid],
        "test": items[n_train + n_valid :],
    }


def write_data_yaml(out_dir: Path, train_ref: str = "train.txt") -> None:
    yaml_text = (
        f"path: {out_dir}\n"
        f"train: {train_ref}\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        "names:\n"
        "  0: dent\n"
        "  1: hole\n"
        "  2: rust\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text)


def write_oversampled_train_list(out_dir: Path) -> int:
    """Repeat hole/rust and yard/dark hard-negative images 2x in train.txt (Phase 2 sampling)."""
    train_imgs = sorted((out_dir / "train" / "images").glob("*"))
    train_lbls = out_dir / "train" / "labels"
    entries = []
    for img_path in train_imgs:
        rel = f"./train/images/{img_path.name}"
        entries.append(rel)
        lbl_path = train_lbls / f"{img_path.stem}.txt"
        cls_ids = {
            l.split()[0]
            for l in lbl_path.read_text().splitlines()
            if l.strip()
        } if lbl_path.exists() else set()
        # Oversample minority/hard classes (1=hole, 2=rust) and yard/dark/hard negatives 2x
        if ("1" in cls_ids) or ("2" in cls_ids) or img_path.name.startswith(("clean_yard_", "clean_dark_", "clean_hard_")):
            entries.append(rel)

    tile_imgs = sorted((out_dir / "train_tiles" / "images").glob("*"))
    for tile_path in tile_imgs:
        entries.append(f"./train_tiles/images/{tile_path.name}")

    (out_dir / "train.txt").write_text("\n".join(entries) + "\n")
    return len(entries)


def generate_train_tiles(out_dir: Path, min_long_side: int = 1000) -> tuple[int, int]:
    """Create 2x2 overlapping (0.58) train-only tiles for high-res images to match tiled inference."""
    train_imgs = sorted((out_dir / "train" / "images").glob("*"))
    train_lbls = out_dir / "train" / "labels"
    tile_img_dir = out_dir / "train_tiles" / "images"
    tile_lbl_dir = out_dir / "train_tiles" / "labels"
    tile_img_dir.mkdir(parents=True, exist_ok=True)
    tile_lbl_dir.mkdir(parents=True, exist_ok=True)

    tiles_written = 0
    boxes_written = 0
    empty_tiles = 0
    max_empty_tiles = 120  # Cap empty tiles so clean crops don't overwhelm defect positives

    for img_path in train_imgs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        if max(w, h) < min_long_side:
            continue

        lbl_path = train_lbls / f"{img_path.stem}.txt"
        boxes = []
        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) >= 5:
                    cid = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    boxes.append((
                        cid,
                        (cx - bw / 2.0) * w,
                        (cy - bh / 2.0) * h,
                        (cx + bw / 2.0) * w,
                        (cy + bh / 2.0) * h,
                    ))

        tw = max(320, int(w * 0.58))
        th = max(320, int(h * 0.58))
        xs = [0, max(0, w - tw)]
        ys = [0, max(0, h - th)]
        for r_idx, y0 in enumerate(ys):
            for c_idx, x0 in enumerate(xs):
                x1_t, y1_t = min(w, x0 + tw), min(h, y0 + th)
                crop_w, crop_h = x1_t - x0, y1_t - y0
                tile_lines = []
                for cid, bx1, by1, bx2, by2 in boxes:
                    orig_area = max(1.0, (bx2 - bx1) * (by2 - by1))
                    ix1 = max(float(x0), bx1)
                    iy1 = max(float(y0), by1)
                    ix2 = min(float(x1_t), bx2)
                    iy2 = min(float(y1_t), by2)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    if inter_area / orig_area < 0.35:
                        continue
                    nx1 = (ix1 - x0) / crop_w
                    ny1 = (iy1 - y0) / crop_h
                    nx2 = (ix2 - x0) / crop_w
                    ny2 = (iy2 - y0) / crop_h
                    nw, nh = nx2 - nx1, ny2 - ny1
                    if nw <= 0.005 or nh <= 0.005:
                        continue
                    ncx, ncy = (nx1 + nx2) / 2.0, (ny1 + ny2) / 2.0
                    tile_lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}")

                is_hard_neg_src = img_path.name.startswith(("clean_yard_", "clean_dark_", "clean_hard_"))
                if not tile_lines:
                    if not is_hard_neg_src or empty_tiles >= max_empty_tiles:
                        continue
                    empty_tiles += 1

                tile_stem = f"{img_path.stem}_tile_r{r_idx}c{c_idx}"
                cv2.imwrite(str(tile_img_dir / f"{tile_stem}.jpg"), img[y0:y1_t, x0:x1_t])
                (tile_lbl_dir / f"{tile_stem}.txt").write_text(
                    "\n".join(tile_lines) + ("\n" if tile_lines else "")
                )
                tiles_written += 1
                boxes_written += len(tile_lines)

    return tiles_written, boxes_written


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    damaged, clean = collect_samples()
    dmg_splits = split_items(damaged)
    cln_splits = split_items(clean)

    class_names = {0: "dent", 1: "hole", 2: "rust"}
    split_hashes = {}

    for split in ["train", "valid", "test"]:
        img_out = OUT_DIR / split / "images"
        lbl_out = OUT_DIR / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        items = dmg_splits[split] + cln_splits[split]
        cls_counts = Counter()
        hashes = set()

        for img_path, lines, out_name in items:
            clipped = clip_yolo_lines(lines)
            shutil.copy2(img_path, img_out / out_name)
            (lbl_out / f"{Path(out_name).stem}.txt").write_text(
                "\n".join(clipped) + ("\n" if clipped else "")
            )
            hashes.add(file_sha256(img_path))
            for l in clipped:
                cls_counts[int(l.split()[0])] += 1

        split_hashes[split] = hashes
        counts_str = ", ".join(f"{class_names[k]}={cls_counts[k]}" for k in sorted(class_names))
        print(
            f"{split:5s}: {len(items):3d} images "
            f"({len(dmg_splits[split])} damaged, {len(cln_splits[split])} clean) | {counts_str}"
        )

    tiles_n, tile_boxes = generate_train_tiles(OUT_DIR)
    train_entries = write_oversampled_train_list(OUT_DIR)
    write_data_yaml(OUT_DIR, train_ref="train.txt")
    print(f"Train-only 2x2 tiles: {tiles_n} tiles ({tile_boxes} boxes)")
    print(f"Oversampled train.txt entries: {train_entries} (2x for hole/rust/yard/dark/hard negatives + tiles)")

    # Verify zero exact duplicate leakage between splits
    assert not (split_hashes["train"] & split_hashes["valid"]), "Leakage: train vs valid"
    assert not (split_hashes["train"] & split_hashes["test"]), "Leakage: train vs test"
    assert not (split_hashes["valid"] & split_hashes["test"]), "Leakage: valid vs test"
    print("\nLeakage check passed: 0 shared image hashes across train/valid/test.")
    print(f"Dataset ready at: {OUT_DIR}")


if __name__ == "__main__":
    main()
