"""Image loading, validation, resizing, CLAHE and YOLO-label parsing."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_BYTES = 25 * 1024 * 1024
MIN_SIDE = 100
WORK_WIDTH = 1600


class ImageValidationError(ValueError):
    """The supplied file cannot be used as a slide image."""


def validate_upload(name: str, data: bytes) -> None:
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ImageValidationError("Unsupported file type. Please upload a JPG, JPEG or PNG image.")
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise ImageValidationError("The file is larger than 25 MB.")
    if not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"):
        raise ImageValidationError("The file content is not a valid JPEG or PNG image.")


def decode_image(data: bytes) -> np.ndarray:
    """Bytes -> RGB uint8 array (EXIF orientation applied by OpenCV)."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if bgr is None:
        raise ImageValidationError("The image could not be decoded; it may be corrupted.")
    if min(bgr.shape[:2]) < MIN_SIDE:
        raise ImageValidationError(f"The image is too small (minimum side is {MIN_SIDE} px).")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_image(path: str | Path) -> np.ndarray:
    path = Path(path)
    data = path.read_bytes()
    validate_upload(path.name, data)
    return decode_image(data)


def resize_to_width(rgb: np.ndarray, width: int = WORK_WIDTH) -> np.ndarray:
    """Downscale so width <= `width`; never upscales."""
    h, w = rgb.shape[:2]
    if w <= width:
        return rgb
    return cv2.resize(rgb, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def clahe_normalize(rgb: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    """LAB-CLAHE lighting normalisation with the Milestone 2 settings."""
    l, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def read_yolo_boxes(label_path: str | Path, w: int, h: int) -> dict[int, tuple[int, int, int, int]]:
    """YOLO txt -> {reagent id: (x1, y1, x2, y2)} in pixels."""
    boxes = {}
    for line in Path(label_path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid, (xc, yc, bw, bh) = int(float(parts[0])), map(float, parts[1:5])
        boxes[cid] = (max(0, int((xc - bw / 2) * w)), max(0, int((yc - bh / 2) * h)),
                      min(w, int((xc + bw / 2) * w)), min(h, int((yc + bh / 2) * h)))
    return boxes
