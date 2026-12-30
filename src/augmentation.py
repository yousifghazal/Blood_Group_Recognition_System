"""Training-only augmentation and class balancing. Never call these on val/test data."""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .config import CLASSES, reagent_states


class AugmentParams(NamedTuple):
    """One random but safe change of a well. NO_CHANGE leaves it as photographed."""
    rotation: float = 0.0  # degrees
    zoom: float = 1.0
    shift_x: float = 0.0  # fraction of the well size
    shift_y: float = 0.0
    flip_h: bool = False
    flip_v: bool = False
    brightness: float = 1.0
    contrast: float = 1.0


NO_CHANGE = AugmentParams()
ROTATION, SHIFT, ZOOM, LIGHT = 20.0, 0.05, (0.92, 1.10), 0.10


def sample_params(rng: np.random.Generator) -> AugmentParams:
    """Rotation +-20 degrees, shift +-5 %, zoom 0.92-1.10, flips, brightness/contrast +-10 %.

    There is no hue or colour shift because reagent colour is meaningful, and no blur, shear,
    elastic warp or generated texture because those could create or erase clumps.
    """
    return AugmentParams(float(rng.uniform(-ROTATION, ROTATION)), float(rng.uniform(*ZOOM)),
                         float(rng.uniform(-SHIFT, SHIFT)), float(rng.uniform(-SHIFT, SHIFT)),
                         bool(rng.random() < 0.5), bool(rng.random() < 0.5),
                         float(rng.uniform(1 - LIGHT, 1 + LIGHT)), float(rng.uniform(1 - LIGHT, 1 + LIGHT)))


def adjust_light(rgb: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    """Same gain and offset for R, G and B, so hue does not change."""
    f = rgb.astype(np.float32)
    mean = float(f.mean())
    return np.clip((f - mean) * contrast + mean * brightness, 0, 255).astype(np.uint8)


def augment_crop(crop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random safe variant of a finished crop (used for figures and the ablation study)."""
    h, w = crop.shape[:2]
    p = sample_params(rng)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), p.rotation, p.zoom)
    m[:, 2] += (p.shift_x * w, p.shift_y * h)
    out = cv2.warpAffine(crop, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if p.flip_h:
        out = out[:, ::-1]
    if p.flip_v:
        out = out[::-1]
    return adjust_light(out, p.brightness, p.contrast)


def balance_well_indices(states: np.ndarray, rng: np.random.Generator, factor: int = 2) -> np.ndarray:
    """Extra (image, reagent) pairs that equalise the six reagent x state strata.

    `states` has shape (n_images, 3). The rarest strata (for example smooth Anti-D, i.e.
    Rh-negative) are oversampled most, so that every stratum ends at `factor` times the
    size of the most common one.
    """
    strata = {(r, s): np.flatnonzero(states[:, r] == s) for r in range(3) for s in (0, 1)}
    target = factor * max(len(v) for v in strata.values())
    extra = [np.stack([rng.choice(v, target - len(v)), np.full(target - len(v), r)], 1)
             for (r, _), v in strata.items() if 0 < len(v) < target]
    return np.concatenate(extra) if extra else np.empty((0, 2), int)


def recombine_slides(classes: np.ndarray, target: int, rng: np.random.Generator):
    """Build training-only synthetic slides from REAL training wells.

    A B- slide is 'smooth Anti-A + clumped Anti-B + smooth Anti-D'. Each of those wells
    exists many times in other classes, so a virtual B- slide is composed from three real
    wells. No pixels are generated. Returns (source index triples, class names) that
    raise every class to `target`.
    """
    states = np.array([reagent_states(c) for c in classes])
    triples, names = [], []
    for cls in CLASSES:
        need = target - int((classes == cls).sum())
        if need <= 0:
            continue
        pools = [np.flatnonzero(states[:, r] == s) for r, s in enumerate(reagent_states(cls))]
        triples.append(np.stack([rng.choice(p, need) for p in pools], 1))
        names += [cls] * need
    if not triples:
        return np.empty((0, 3), int), np.array([], str)
    return np.concatenate(triples), np.array(names)
