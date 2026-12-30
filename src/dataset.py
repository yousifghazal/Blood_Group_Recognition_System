"""Dataset indexing, slide grouping, leakage-safe splits and the crop cache."""
from __future__ import annotations

import datetime as dt
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from .config import CACHE_DIR, CLASSES, CROP_SIZE, ROOT, SEED, find_dataset, reagent_states
from .preprocessing import load_image, read_yolo_boxes, resize_to_width
from .roi_extraction import WellDetectionError, crop_well, detect_wells, iou

SLIDE_GAP_SECONDS = 120  # photos of one capture group are < 90 s apart; groups are minutes apart


def _capture_time(path: Path) -> dt.datetime | None:
    exif = Image.open(path).getexif()
    raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)
    return dt.datetime.strptime(str(raw)[:19], "%Y:%m:%d %H:%M:%S") if raw else None


def build_index(images_root: Path, labels_root: Path) -> pd.DataFrame:
    """One row per image. `slide` is a capture-group id: photos of the same class taken
    within two minutes show the same slide (rarely, two slides prepared together)."""
    rows = [dict(image=p.stem, cls=c, path=str(p), label=str(labels_root / c / f"{p.stem}.txt"),
                 time=_capture_time(p))
            for c in CLASSES for p in sorted((images_root / c).glob("*.jpg"))]
    df = pd.DataFrame(rows).sort_values(["time", "image"], ignore_index=True)
    gap = df["time"].diff().dt.total_seconds()
    df["slide"] = ((gap > SLIDE_GAP_SECONDS) | (df["cls"] != df["cls"].shift()) | gap.isna()).cumsum() - 1
    return df


def assign_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Whole capture groups go to train / val / test (about 60 / 20 / 20), class by class.

    Every class gets at least one test group. All B- photos form ONE group, so B- can only
    be in one split. It goes to test: that is the only way to measure B- recognition on a
    slide the models have never seen. `fold` is used for grouped 5-fold cross-validation.
    """
    df = df.copy()
    folds = np.zeros(len(df), int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # B- has fewer images than folds; expected
        for k, (_, idx) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed)
                                     .split(df, df["cls"], df["slide"])):
            folds[idx] = k
    df["fold"] = folds
    rng = np.random.default_rng(seed)
    df["split"] = "train"
    for c in CLASSES:
        ids = rng.permutation(df.loc[df["cls"] == c, "slide"].unique())
        n_test = max(1, round(0.2 * len(ids)))
        n_val = max(1, round(0.2 * len(ids))) if len(ids) >= 3 else 0
        df.loc[df["slide"].isin(ids[:n_test]), "split"] = "test"
        df.loc[df["slide"].isin(ids[n_test:n_test + n_val]), "split"] = "val"
    return df


def load_crops(use_cache: bool = True):
    """Return (index, crops_annotated, crops_detected, detection table).

    crops_* have shape (n, 3, 128, 128, 3). Detected crops are what a user upload gets;
    they are zero where detection failed.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    f_idx, f_npz = CACHE_DIR / "index.csv", CACHE_DIR / "crops.npz"
    if use_cache and f_idx.exists() and f_npz.exists():
        z = np.load(f_npz)
        idx = pd.read_csv(f_idx, parse_dates=["time"])
        idx[["path", "label"]] = idx[["path", "label"]].map(lambda p: str(ROOT / p))
        return idx, z["ann"], z["det"], z["iou"]
    df = assign_splits(build_index(*find_dataset()))

    def one(row):
        rgb = resize_to_width(load_image(row.path))
        h, w = rgb.shape[:2]
        gt = read_yolo_boxes(row.label, w, h)
        ann = np.stack([crop_well(rgb, gt[i]) for i in range(3)])
        try:
            boxes = detect_wells(rgb)
            return ann, np.stack([crop_well(rgb, b) for b in boxes]), [iou(gt[i], boxes[i]) for i in range(3)]
        except WellDetectionError:
            return ann, np.zeros_like(ann), [0.0] * 3

    with ThreadPoolExecutor(6) as ex:
        out = list(ex.map(one, df.itertuples()))
    ann, det, ious = (np.stack([np.asarray(o[i]) for o in out]) for i in range(3))
    # Paths are saved relative to the project, so the folder can be moved or copied.
    inside = lambda p: Path(p).relative_to(ROOT).as_posix() if Path(p).is_relative_to(ROOT) else p
    df.assign(path=df.path.map(inside), label=df.label.map(inside)).to_csv(f_idx, index=False)
    np.savez(f_npz, ann=ann, det=det, iou=ious)
    return df, ann, det, ious


def states_of(classes) -> np.ndarray:
    return np.array([reagent_states(c) for c in classes])


def reagent_warnings(crops: np.ndarray) -> np.ndarray:
    """True for photos where a reagent colour does not fit its position (see check_reagents)."""
    from .feature_extraction import check_reagents
    return np.array([bool(check_reagents(c)) for c in crops])
