"""Hand-crafted colour, texture and agglutination features for one well crop.

The first 53 values describe the whole crop. The last 24 look only at the drop itself: they
separate blood from reagent and measure fine texture at the rim as well as in the centre.
They target two known failure types: very fine clumping that shows mostly near the rim, and
one large clump surrounded by clear reagent."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from .config import CROP_SIZE, REAGENTS

GLCM_PROPS = ("contrast", "homogeneity", "energy", "correlation")
DROP_FEATURES = (
    ["drop_area", "blood_fraction", "reagent_clump_distance", "blood_bimodality", "boundary_sharpness",
     "boundary_length", "largest_clump_share", "clump_solidity", "green_spread"]
    + [f"{z}_{m}" for z in ("core", "rim") for m in ("fine_energy", "laplacian", "local_std_p50", "local_std_p90")]
    + [f"drop_lbp_{m}" for m in ("flat", "edge", "corner", "nonuniform")]
    + ["fine_energy_ratio", "red_fine_energy", "clear_gap_fraction"])
FEATURE_NAMES = (
    [f"{s}_{c}_{m}" for s, chans in (("rgb", "rgb"), ("hsv", "hsv"), ("lab", "lab"))
     for m in ("mean", "std") for c in chans]
    + [f"glcm_{p}_d{d}" for d in (2, 6) for p in (*GLCM_PROPS, "entropy")]
    + [f"lbp_{i}" for i in range(18)]
    + ["laplacian_logvar", "edge_density", "local_std", "otsu_separation",
       "dark_fraction", "clump_count", "largest_clump_fraction"]
    + DROP_FEATURES)


def extract_features(crop_rgb: np.ndarray) -> np.ndarray:
    img = cv2.resize(crop_rgb, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    feats: list[float] = []
    for space in (img, cv2.cvtColor(img, cv2.COLOR_RGB2HSV), cv2.cvtColor(img, cv2.COLOR_RGB2LAB)):
        mean, std = cv2.meanStdDev(space)
        feats += [*mean.ravel(), *std.ravel()]

    glcm = graycomatrix(gray // 8, [2, 6], [0, np.pi / 2], levels=32, symmetric=True, normed=True)
    props = {p: graycoprops(glcm, p).mean(axis=1) for p in GLCM_PROPS}
    for d in range(2):
        feats += [props[p][d] for p in GLCM_PROPS]
        g = glcm[:, :, d].mean(axis=2)
        feats.append(float(-(g[g > 0] * np.log2(g[g > 0])).sum()))

    lbp = local_binary_pattern(gray, 16, 2, method="uniform")
    feats += list(np.bincount(lbp.astype(int).ravel(), minlength=18) / lbp.size)

    # Agglutination measurements on the central region (ignores the drop border).
    m = CROP_SIZE // 6
    c = gray[m:-m, m:-m]
    f = c.astype(np.float32)
    mean = cv2.blur(f, (7, 7))
    local_std = np.sqrt(np.maximum(cv2.blur(f * f, (7, 7)) - mean * mean, 0)).mean()
    t, dark = cv2.threshold(c, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    sep = (f[dark == 0].mean() - f[dark == 1].mean()) if 0 < dark.sum() < dark.size else 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(dark)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas >= 6]
    feats += [np.log1p(cv2.Laplacian(gray, cv2.CV_64F).var()),
              (cv2.Canny(c, 60, 140) > 0).mean(), local_std, sep, dark.mean(),
              np.log1p(len(areas)), (areas.max() / dark.size) if len(areas) else 0.0]
    return np.asarray(feats + drop_features(img), np.float32)


_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def _uniform_table() -> np.ndarray:
    """8-bit pattern -> number of set bits, or 9 when the circle changes more than twice."""
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    changes = (bits != np.roll(bits, 1, axis=1)).sum(1)
    return np.where(changes <= 2, bits.sum(1), 9).astype(np.uint8)


_UNIFORM = _uniform_table()


def _lbp3(gray: np.ndarray) -> np.ndarray:
    """Uniform local binary pattern of the eight direct neighbours."""
    p = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    code = np.zeros_like(gray)
    for bit, (dy, dx) in enumerate(((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))):
        code |= (p[dy:dy + gray.shape[0], dx:dx + gray.shape[1]] >= gray).astype(np.uint8) << bit
    return _UNIFORM[code]


def drop_mask(lab: np.ndarray) -> np.ndarray:
    """Pixels of the drop: the filled outline of everything that differs from the white tile."""
    h, w = lab.shape[:2]
    band = np.zeros((h, w), bool)
    band[:6], band[-6:], band[:, :6], band[:, -6:] = True, True, True, True
    light = band & (lab[..., 0] >= np.percentile(lab[..., 0][band], 60))
    tile = np.median(lab[light], axis=0)
    dist = np.linalg.norm((cv2.GaussianBlur(lab, (3, 3), 0) - tile) * (0.5, 1, 1), axis=2)
    mask = cv2.morphologyEx((dist > 6).astype(np.uint8), cv2.MORPH_CLOSE, _K9)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros((h, w), np.uint8)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    if out.mean() < 0.15:  # nothing usable: fall back to a centred disc
        out[:] = 0
        cv2.circle(out, (w // 2, h // 2), int(0.42 * min(h, w)), 1, -1)
    return out


def drop_features(img: np.ndarray) -> list[float]:
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    drop = drop_mask(lab)
    # The outline of the drop is an edge in every photo, so it says nothing about clumping.
    inner = cv2.erode(drop, _K5, iterations=2).astype(bool)
    # Reflections are brighter than anything else in the drop and have sharp borders.
    glare = (lab[..., 0] > 215) & (np.linalg.norm(lab[..., 1:] - 128, axis=2) < 9)
    glare = cv2.dilate((glare & (cv2.GaussianBlur(lab[..., 0], (0, 0), 6) < 190)).astype(np.uint8), _K5).astype(bool)
    use = inner & ~glare
    if use.sum() < 200:
        use = inner if inner.sum() >= 200 else drop.astype(bool)

    # Blood absorbs green light; white tile and all three reagents reflect it.
    green = img[..., 1].astype(np.float32)
    g = green[use]
    t, _ = cv2.threshold(img[..., 1][use].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    blood = use & (green <= t)
    rest = use & ~blood
    total = float(use.sum())
    share = blood.sum() / total
    distance = bimodality = 0.0
    if blood.any() and rest.any():
        distance = float(np.linalg.norm(np.median(lab[blood], 0) - np.median(lab[rest], 0)))
        between = share * (1 - share) * (green[blood].mean() - green[rest].mean()) ** 2
        bimodality = float(between / (g.var() + 1e-6))

    gx, gy = cv2.Sobel(green, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(green, cv2.CV_32F, 0, 1) / 8
    slope = np.sqrt(gx * gx + gy * gy)
    clean = cv2.morphologyEx(blood.astype(np.uint8), cv2.MORPH_OPEN, _K3)
    edge = (cv2.morphologyEx(blood.astype(np.uint8), cv2.MORPH_GRADIENT, _K3) > 0) & cv2.erode(use.astype(np.uint8), _K3).astype(bool)
    sharp = float(slope[edge].mean()) if edge.any() else 0.0
    n, _, stats, _ = cv2.connectedComponentsWithStats(clean)
    largest = solidity = 0.0
    if n > 1:
        k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        largest = float(stats[k, cv2.CC_STAT_AREA] / max(1, clean.sum()))
        solidity = float(stats[k, cv2.CC_STAT_AREA] / (stats[k, cv2.CC_STAT_WIDTH] * stats[k, cv2.CC_STAT_HEIGHT]))
    feats = [float(drop.mean()), share, distance, bimodality, sharp, edge.sum() / total, largest, solidity, float(g.std())]

    # Fine texture in the centre and near the rim. Weak, fine clumps often show only at the rim.
    fine = np.abs(green - cv2.GaussianBlur(green, (0, 0), 1.5))
    lap = np.abs(cv2.Laplacian(green, cv2.CV_32F))
    mean = cv2.blur(green, (5, 5))
    spread = np.sqrt(np.maximum(cv2.blur(green * green, (5, 5)) - mean * mean, 0))
    depth = cv2.distanceTransform(drop, cv2.DIST_L2, 3)
    core = use & (depth > 0.45 * depth.max())
    zones = [z if z.sum() >= 50 else use for z in (core, use & ~core)]
    energy = []
    for z in zones:
        energy.append(float(fine[z].mean()))
        feats += [np.log1p(energy[-1]), np.log1p(float(lap[z].mean())), *np.log1p(np.percentile(spread[z], (50, 90)))]

    # 3 x 3 LBP on every third grey level, so sensor noise counts as flat.
    lbp = _lbp3(np.round(green / 3).astype(np.uint8))[use]
    feats += [float(np.isin(lbp, v).mean()) for v in ((8,), (3, 4, 5), (0, 1, 2, 6, 7), (9,))]
    red = lab[..., 1]
    feats += [np.log((energy[1] + 0.5) / (energy[0] + 0.5)), np.log1p(float(np.abs(red - cv2.GaussianBlur(red, (0, 0), 1.5))[use].mean())),
              float((green[use] > 150).mean())]
    return [float(v) for v in feats]


def reagent_colour(crop_rgb: np.ndarray) -> np.ndarray | None:
    """Median LAB (a, b) of the reagent between the clumps, or None when blood covers the drop."""
    lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    drop = cv2.erode(drop_mask(lab), _K3, iterations=3).astype(bool)
    clear = drop & (crop_rgb[..., 1] > 110)  # blood absorbs green light
    if clear.sum() < max(150, 0.05 * drop.sum()):
        return None
    return np.median(lab[clear][:, 1:], axis=0) - 128


def check_reagents(crops) -> list[str]:
    """Warnings for wells whose reagent colour does not fit their position.

    Anti-A is blue, Anti-B yellow and Anti-D clear. A swapped slide would otherwise get a
    confident but wrong group. Limits come from training and validation photos. A smooth well
    hides its reagent, so nothing can be said about it.
    """
    out = []
    for r, crop in enumerate(crops):
        c = reagent_colour(crop)
        if c is None:
            continue
        a, b = c
        if r != 1 and b > 28 and a < 8:
            out.append(f"Yellow reagent (Anti-B) found in the {REAGENTS[r]} position; check the well order.")
        elif r != 0 and a < -6 and b < 5:
            out.append(f"Blue reagent (Anti-A) found in the {REAGENTS[r]} position; check the well order.")
    return out


def rgb_baseline_features(crop_rgb: np.ndarray) -> np.ndarray:
    """The six Milestone 2 features per well (RGB mean and std)."""
    px = crop_rgb.reshape(-1, 3).astype(np.float32)
    return np.concatenate([px.mean(0), px.std(0)])
