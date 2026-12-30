"""Automatic reagent-well detection.

Milestone 2 cropped wells with the dataset's YOLO-format label files, which do not
exist for a new upload. This detector finds the three drops from colour: blood and the
blue/yellow reagents are saturated, while the white tile and dark bench are not. Each box
is then refined against the tile next to the drop, which recovers pale reagent.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import CROP_SIZE

DETECT_WIDTH = 640
Box = tuple[int, int, int, int]


class WellDetectionError(RuntimeError):
    """Fewer than three plausible reagent wells were found."""


def _drop_mask(small: np.ndarray, low: float = 7.0, high: float = 11.0, close: int = 13) -> np.ndarray:
    """Hysteresis on chroma: pale reagent (> low) is kept only if it touches strong colour (> high)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[..., 0] > np.percentile(lab[..., 0], 60)
    if not light.any():  # perfectly even tile, for example a rendered image
        light = lab[..., 0] >= np.percentile(lab[..., 0], 60)
    # Chroma relative to the tile colour removes any global colour cast.
    ref = np.median(lab[light][:, 1:], axis=0)
    chroma = np.linalg.norm(lab[..., 1:] - ref, axis=2)
    ellipse = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx((chroma > low).astype(np.uint8), cv2.MORPH_OPEN, ellipse(5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ellipse(close))
    n, labels = cv2.connectedComponents(mask)
    strong = np.bincount(labels[chroma > high], minlength=n) >= 60
    strong[0] = False
    return strong[labels].astype(np.uint8)


def _refine(small: np.ndarray, box: tuple, grow: float = 0.4, low: float = 3.5) -> tuple:
    """Re-measure one drop against the tile right around it.

    The global mask misses the faint halo of pale reagent (mostly Anti-A) and can swallow a
    stray speck next to a drop. Here the tile colour is taken from a ring around the drop, so
    a much lower threshold is safe. The first box is kept when the result is implausible, for
    example when it leaks into a shadow, a finger or the bench.
    """
    h, w = small.shape[:2]
    x, y, bw, bh = box
    x0, y0 = max(0, round(x - grow * bw)), max(0, round(y - grow * bh))
    x3, y3 = min(w, round(x + (1 + grow) * bw)), min(h, round(y + (1 + grow) * bh))
    lab = cv2.cvtColor(cv2.GaussianBlur(small[y0:y3, x0:x3], (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    inside = (slice(y - y0, y - y0 + bh), slice(x - x0, x - x0 + bw))
    ring = np.ones(lab.shape[:2], bool)
    ring[inside] = False
    if ring.sum() < 50:
        return box
    tile = ring & (lab[..., 0] > np.percentile(lab[..., 0][ring], 40))
    if not tile.any():
        tile = ring
    chroma = np.linalg.norm(lab[..., 1:] - np.median(lab[tile][:, 1:], axis=0), axis=2)
    mask = (chroma > max(low, 3 * float(np.median(chroma[tile])))).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    overlap = np.bincount(labels[inside].ravel(), minlength=n)
    overlap[0] = 0
    if not overlap.any():
        return box
    rx, ry, rw, rh, area = (int(v) for v in stats[overlap.argmax()])
    leaks = ((rx <= 0 < x0) or (ry <= 0 < y0) or (rx + rw >= x3 - x0 and x3 < w) or (ry + rh >= y3 - y0 and y3 < h))
    if leaks or area < 0.35 * rw * rh or rw * rh < 0.45 * bw * bh:
        return box
    return rx + x0, ry + y0, rw, rh


def detect_wells(rgb: np.ndarray) -> list[Box]:
    """Return three boxes ordered left to right: Anti-A, Anti-B, Anti-D.

    Settings were chosen on training and validation slides; paler drops trigger the lower ones.
    """
    error: WellDetectionError | None = None
    for low, high in ((7, 11), (6, 11), (5, 11), (6, 6), (5, 5)):
        try:
            return _detect(rgb, low=low, high=high)
        except WellDetectionError as err:
            error = err
    raise error


def _detect(rgb: np.ndarray, pad: float = 0.04, **mask_args) -> list[Box]:
    h, w = rgb.shape[:2]
    scale = min(1.0, DETECT_WIDTH / w)
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    n, _, stats, _ = cv2.connectedComponentsWithStats(_drop_mask(small, **mask_args))
    cands = []
    for x, y, bw, bh, area in stats[1:n]:
        if area < 0.003 * sh * sw or not 0.35 < bw / bh < 2.9 or area / (bw * bh) < 0.4:
            continue
        if bw > 0.45 * sw or bh > 0.95 * sh:
            continue
        # A drop is fully inside the frame; fingers and bench objects are cut by two edges.
        if (x <= 1 or x + bw >= sw - 1) and (y <= 1 or y + bh >= sh - 1):
            continue
        cands.append((area, x, y, bw, bh))
    cands = sorted(cands, reverse=True)[:3]
    if len(cands) < 3:
        raise WellDetectionError(
            f"Only {len(cands)} reagent well(s) found; three separate drops on a light tile are needed.")
    areas = [c[0] for c in cands]
    if areas[0] > 12 * areas[2]:
        raise WellDetectionError("The detected regions differ too much in size to be three reagent wells.")
    boxes = []
    for _, *found in sorted(cands, key=lambda c: c[1]):
        x, y, bw, bh = _refine(small, tuple(int(v) for v in found))
        px, py = pad * bw, pad * bh
        boxes.append((max(0, int((x - px) / scale)), max(0, int((y - py) / scale)),
                      min(w, int((x + bw + px) / scale)), min(h, int((y + bh + py) / scale))))
    if any(boxes[i + 1][0] < (boxes[i][0] + boxes[i][2]) / 2 for i in range(2)):
        raise WellDetectionError("The wells are not laid out left to right (Anti-A, Anti-B, Anti-D).")
    return boxes


def crop_well(rgb: np.ndarray, box: Box, size: int = CROP_SIZE) -> np.ndarray:
    x1, y1, x2, y2 = box
    return cv2.resize(rgb[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


def iou(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter + 1e-9)
