"""Cached feature matrices for the real photos, the balanced training set and the CV folds."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import augmentation, feature_extraction, synthesis
from .augmentation import augment_crop
from .config import CACHE_DIR, SEED, TRAIN_DIR
from .feature_extraction import FEATURE_NAMES, extract_features, rgb_baseline_features
from .preprocessing import clahe_normalize
from .runtime import full_speed

full_speed()  # also runs in every joblib worker, because workers import this module

N_AUG = 4
JOBS = 8


def _version(*parts) -> str:
    """Changes when the feature code or the recipe changes, so an old cache is never reused."""
    h = hashlib.sha1()
    for module in (feature_extraction, augmentation, synthesis):
        h.update(Path(module.__file__).read_bytes())
    for p in parts:
        h.update(p if isinstance(p, bytes) else np.ascontiguousarray(p).tobytes())
    return h.hexdigest()


def _cached(name: str, version: str, use_cache: bool):
    f = CACHE_DIR / name
    if use_cache and f.exists():
        z = np.load(f)
        if "version" in z.files and str(z["version"]) == version:
            return {k: z[k] for k in z.files if k != "version"}
    return None


def _row(i, ann, det):
    cv2.setNumThreads(1)
    rng = np.random.default_rng([SEED, i])
    return (np.stack([extract_features(c) for c in ann]), np.stack([extract_features(c) for c in det]),
            np.stack([[extract_features(augment_crop(c, rng)) for _ in range(N_AUG)] for c in ann]),
            np.stack([extract_features(clahe_normalize(c)) for c in ann]),
            np.stack([rgb_baseline_features(c) for c in ann]),
            np.stack([rgb_baseline_features(clahe_normalize(c)) for c in ann]))


def load_features(ann, det, use_cache=True) -> dict[str, np.ndarray]:
    """Real photos. ann/det/clahe: (n,3,d); aug: (n,3,N_AUG,d); rgb/rgb_clahe: (n,3,6)."""
    version = _version(ann[::50], det[::50])
    hit = _cached("features.npz", version, use_cache)
    if hit:
        return hit
    out = Parallel(n_jobs=JOBS)(delayed(_row)(i, ann[i], det[i]) for i in range(len(ann)))
    names = ["ann", "det", "aug", "clahe", "rgb", "rgb_clahe"]
    feats = {k: np.stack([o[j] for o in out]) for j, k in enumerate(names)}
    np.savez(CACHE_DIR / "features.npz", version=version, **feats)
    return feats


def _file_features(paths):
    cv2.setNumThreads(1)
    return np.stack([[extract_features(c) for c in synthesis.split_slide(Path(p).read_bytes())] for p in paths])


def load_training_features(plan: pd.DataFrame, folder: Path = TRAIN_DIR, use_cache=True) -> np.ndarray:
    """(n slides, 3, d) features of the saved, balanced training slides."""
    version = _version(plan.to_csv(index=False).encode())
    hit = _cached("train_features.npz", version, use_cache)
    if hit:
        return hit["x"]
    files = [str(folder / f) for f in plan["file"]]
    x = np.concatenate(Parallel(n_jobs=JOBS)(delayed(_file_features)(files[i:i + 50]) for i in range(0, len(files), 50)))
    np.savez(CACHE_DIR / "train_features.npz", version=version, x=x)
    return x


def _photo_features(photo, jobs):
    cv2.setNumThreads(1)
    return [extract_features(synthesis.render_crop(photo[r], params)) for _, _, r, params in jobs]


def load_fold_features(plans: list[pd.DataFrame], patches: np.ndarray, use_cache=True) -> list[np.ndarray]:
    """Features of one balanced training set per CV fold, rendered in memory."""
    version = _version(*(p.to_csv(index=False).encode() for p in plans))
    hit = _cached("fold_features.npz", version, use_cache)
    if hit:
        return [hit[f"x{k}"] for k in range(len(plans))]
    todo: dict[int, list] = {}
    for k, plan in enumerate(plans):
        for src, wells in synthesis.wells_by_source(plan).items():
            todo.setdefault(src, []).extend((k, *w) for w in wells)
    sources = sorted(todo)
    # The parent reads each photo once and in order; workers only compute.
    done = Parallel(n_jobs=JOBS)(delayed(_photo_features)(np.array(patches[s]), todo[s]) for s in sources)
    out = [np.empty((len(p), 3, len(FEATURE_NAMES)), np.float32) for p in plans]
    for s, rows in zip(sources, done):
        for (k, i, r, _), x in zip(todo[s], rows):
            out[k][i, r] = x
    np.savez(CACHE_DIR / "fold_features.npz", version=version, **{f"x{k}": x for k, x in enumerate(out)})
    return out


def well_training_set(feats, y, train_idx, rng):
    """Training set of the previous version: real wells plus augmented copies that equalise the
    six strata. Kept only as the reference that the 1,000-per-class set is compared with."""
    from .augmentation import balance_well_indices
    d = feats["ann"].shape[-1]
    x = [feats["ann"][train_idx].reshape(-1, d)]
    t = [y[train_idx].reshape(-1)]
    extra = balance_well_indices(y[train_idx], rng)
    img, reagent = train_idx[extra[:, 0]], extra[:, 1]
    x.append(feats["aug"][img, reagent, rng.integers(0, N_AUG, len(extra))])
    t.append(y[img, reagent])
    return np.concatenate(x), np.concatenate(t)
