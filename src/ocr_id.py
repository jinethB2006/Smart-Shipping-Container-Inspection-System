"""Simple ISO 6346 shipping container ID reader using OCR + check-digit validation."""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Common ISO 6346 size/type codes (optional metadata lookup)
SIZE_TYPE_TABLE = {
    "22G1": "20ft Standard Dry",
    "22G0": "20ft Standard Dry",
    "22R1": "20ft Refrigerated",
    "22T1": "20ft Tank",
    "22U1": "20ft Open Top",
    "42G1": "40ft Standard Dry",
    "42G0": "40ft Standard Dry",
    "42R1": "40ft Refrigerated",
    "45G1": "40ft High Cube Dry",
    "45G0": "40ft High Cube Dry",
    "45R1": "40ft High Cube Refrigerated",
    "L5G1": "45ft High Cube Dry",
}

DIGIT_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B"}
LETTER_TO_DIGIT = {"O": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8"}


def _build_letter_values() -> dict[str, int]:
    vals, n = {}, 10
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if n % 11 == 0:
            n += 1
        vals[ch] = n
        n += 1
    return vals


LETTER_VALUES = _build_letter_values()


def check_digit(code10: str) -> int:
    """Compute ISO 6346 check digit for the first 10 characters (4 letters + 6 digits)."""
    total = 0
    for i, ch in enumerate(code10):
        val = LETTER_VALUES[ch] if ch.isalpha() else int(ch)
        total += val * (2 ** i)
    return (total % 11) % 10


def is_valid_iso6346(code: str) -> bool:
    code = re.sub(r"[^A-Z0-9]", "", code.upper())
    if not re.fullmatch(r"[A-Z]{3}[UJZ]\d{7}", code):
        return False
    return check_digit(code[:10]) == int(code[10])


def fix_positional_chars(raw11: str) -> tuple[str, int]:
    """Fix common OCR swaps and return (fixed_code, num_swaps)."""
    chars = list(raw11.upper())
    swaps = 0
    for i in range(3):
        mapped = DIGIT_TO_LETTER.get(chars[i], chars[i])
        if mapped != chars[i]:
            swaps += 1
        chars[i] = mapped
    # Position 3 is equipment category (U, J, Z)
    if chars[3] == "0":
        chars[3] = "U"
        swaps += 1
    for i in range(4, 11):
        mapped = LETTER_TO_DIGIT.get(chars[i], chars[i])
        if mapped != chars[i]:
            swaps += 1
        chars[i] = mapped
    return "".join(chars), swaps


def find_valid_ids_in_text(text: str, max_swaps: int = 2) -> tuple[list[str], list[str]]:
    """Extract valid ISO 6346 IDs and raw 11-char candidates from an OCR string."""
    cleaned = re.sub(r"[^A-Z0-9]", "", text.upper())
    valid, raw_guesses = [], []
    if len(cleaned) < 11:
        return valid, raw_guesses

    for start in range(len(cleaned) - 10):
        window = cleaned[start : start + 11]
        fixed, swaps = fix_positional_chars(window)
        if swaps <= max_swaps and re.fullmatch(r"[A-Z]{3}[UJZ]\d{7}", fixed):
            raw_guesses.append(window)
            if is_valid_iso6346(fixed) and fixed not in valid:
                valid.append(fixed)
    return valid, raw_guesses


def find_size_type_code(text: str) -> str | None:
    tokens = re.findall(r"[A-Z0-9]{4}", text.upper())
    for tok in tokens:
        if tok in SIZE_TYPE_TABLE:
            return tok
    # Positional fix for size/type codes (format: 2 digits + 1 letter + 1 digit, e.g. 22G1)
    size_d2l = {**DIGIT_TO_LETTER, "6": "G"}
    for tok in tokens:
        fixed = (
            LETTER_TO_DIGIT.get(tok[0], tok[0])
            + LETTER_TO_DIGIT.get(tok[1], tok[1])
            + size_d2l.get(tok[2], tok[2])
            + LETTER_TO_DIGIT.get(tok[3], tok[3])
        )
        if fixed in SIZE_TYPE_TABLE:
            return fixed
    return None


def _run_paddleocr(img_bgr) -> list[tuple[str, float]]:
    from paddleocr import PaddleOCR  # type: ignore

    if not hasattr(_run_paddleocr, "_engine"):
        _run_paddleocr._engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    res = _run_paddleocr._engine.ocr(img_bgr, cls=True)
    items = []
    for line in (res or []):
        for det in (line or []):
            txt, conf = det[1]
            items.append((txt, float(conf)))
    return items


def _run_easyocr(img_bgr) -> list[tuple[str, float]]:
    import easyocr  # type: ignore

    if not hasattr(_run_easyocr, "_reader"):
        _run_easyocr._reader = easyocr.Reader(["en"], verbose=False)
    res = _run_easyocr._reader.readtext(img_bgr)
    return [(txt, float(conf)) for (_, txt, conf) in res]


def _run_tesseract_cli(img_bgr) -> list[tuple[str, float]]:
    if shutil.which("tesseract") is None:
        raise RuntimeError("No OCR backend found. Install 'paddleocr' or 'easyocr', or system 'tesseract'.")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Upscale small crops slightly to help Tesseract on painted lettering
    h, w = gray.shape
    if max(h, w) < 900:
        gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        cv2.imwrite(tmp.name, gray)
        out = subprocess.run(
            ["tesseract", tmp.name, "stdout", "--psm", "11"],
            capture_output=True, text=True, check=False,
        )
        lines = [l.strip() for l in out.stdout.splitlines() if l.strip()]
        return [(line, 0.50) for line in lines]


def detect_ocr_backend() -> str:
    for name, mod in [("paddleocr", "paddleocr"), ("easyocr", "easyocr")]:
        try:
            __import__(mod)
            return name
        except ImportError:
            continue
    if shutil.which("tesseract"):
        return "tesseract"
    raise RuntimeError("No OCR engine available. Install paddleocr, easyocr, or tesseract.")


def ocr_tokens(img_bgr, backend: str) -> list[tuple[str, float]]:
    if backend == "paddleocr":
        return _run_paddleocr(img_bgr)
    if backend == "easyocr":
        return _run_easyocr(img_bgr)
    return _run_tesseract_cli(img_bgr)


def read_container_id_from_frame(img_bgr, backend: str | None = None) -> dict:
    """Read and validate a container ID from an in-memory BGR image (checks 0, 90, and 270 deg)."""
    if img_bgr is None:
        raise ValueError("Input image frame is empty.")

    backend = backend or detect_ocr_backend()
    rotations = [
        ("0deg", img_bgr),
        ("90deg_cw", cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)),
        ("270deg_cw", cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)),
    ]

    valid_ids = []
    raw_guesses = []
    size_type = None

    for _, rot_img in rotations:
        tokens = ocr_tokens(rot_img, backend)
        texts = [t for t, _ in tokens]

        joined = " ".join(texts)
        if size_type is None:
            size_type = find_size_type_code(joined)

        # Check individual lines and 2-3 adjacent tokens (avoid joining unrelated whole-frame text)
        candidates = list(texts)
        for i in range(len(texts)):
            if i + 1 < len(texts):
                candidates.append(texts[i] + " " + texts[i + 1])
            if i + 2 < len(texts):
                candidates.append(texts[i] + " " + texts[i + 1] + " " + texts[i + 2])

        for text_block in candidates:
            v, r = find_valid_ids_in_text(text_block)
            for code in v:
                if code not in valid_ids:
                    valid_ids.append(code)
            raw_guesses.extend(r)

        if valid_ids:
            break  # stop rotating once a check-digit-valid ID is found

    if valid_ids:
        return {
            "id": valid_ids[0],
            "status": "VALID",
            "best_raw": raw_guesses[0] if raw_guesses else valid_ids[0],
            "size_type": size_type,
            "size_type_desc": SIZE_TYPE_TABLE.get(size_type) if size_type else None,
            "backend": backend,
        }

    return {
        "id": None,
        "status": "UNREADABLE",
        "best_raw": raw_guesses[0] if raw_guesses else None,
        "size_type": size_type,
        "size_type_desc": SIZE_TYPE_TABLE.get(size_type) if size_type else None,
        "backend": backend,
    }


def read_container_id(image_path: Path, backend: str | None = None) -> dict:
    """Read and validate a container ID from an image file."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return read_container_id_from_frame(img, backend=backend)


def run_self_test() -> None:
    """Verify ISO 6346 check digit and positional OCR error correction."""
    assert is_valid_iso6346("CSQU3054383") is True
    assert is_valid_iso6346("CSQU3054384") is False   # 1-digit error caught
    assert is_valid_iso6346("MSKU0000000") is False

    # Simulate OCR reading '0' instead of 'O' in owner and 'B' instead of '8' in serial
    valid, raw = find_valid_ids_in_text("CSQ U 30543B3")
    fixed_test, swaps_test = fix_positional_chars("0SQU30543B3")
    assert fixed_test == "OSQU3054383" and swaps_test == 2
    assert valid == ["CSQU3054383"], f"Expected ['CSQU3054383'], got {valid}"
    # Reject noisy tokens requiring too many swaps (e.g. VLWU5IO25OL has 3 swaps)
    noisy_valid, _ = find_valid_ids_in_text("VLWU5IO25OL")
    assert noisy_valid == [], f"Expected noisy false match rejected, got {noisy_valid}"

    print("ISO 6346 self-test passed:")
    for sample in ["CSQU3054383", "CSQU3054384", "MSKU0000000"]:
        status = "VALID" if is_valid_iso6346(sample) else "INVALID"
        print(f"  {sample} -> {status} (expected check digit: {check_digit(sample[:10])})")


def main():
    parser = argparse.ArgumentParser(description="Read and validate ISO 6346 container IDs.")
    parser.add_argument("source", nargs="?", default=None, help="Image file or folder (omit to run self-test)")
    parser.add_argument("--backend", choices=["paddleocr", "easyocr", "tesseract"], default=None)
    args = parser.parse_args()

    if args.source is None:
        run_self_test()
        print("\nUsage: python3 src/ocr_id.py path/to/container_image.jpg")
        return

    src = Path(args.source)
    if src.is_file():
        images = [src]
    elif src.is_dir():
        images = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    else:
        raise FileNotFoundError(f"Input not found: {src}")

    for img_path in images:
        res = read_container_id(img_path, backend=args.backend)
        id_str = res["id"] or f"UNREADABLE (raw guess: {res['best_raw']})"
        size_str = f" | type: {res['size_type']} ({res['size_type_desc']})" if res["size_type"] else ""
        print(f"{img_path.name:28s} -> [{res['status']}] {id_str}{size_str}  (via {res['backend']})")


if __name__ == "__main__":
    main()
