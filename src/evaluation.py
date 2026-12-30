"""Metrics shared by every model so that all of them are compared the same way."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

from .classification_logic import MIN_WELL_CONFIDENCE, states_to_group
from .config import CLASSES


def groups_from_probs(p: np.ndarray) -> np.ndarray:
    return np.array([states_to_group(*(row >= 0.5)) for row in np.asarray(p)])


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """95 % Wilson interval for k successes in n independent trials."""
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, r = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - r), min(1.0, c + r)]


def evaluate(y_true, y_pred, slides, well_true=None, well_prob=None, warned=None) -> dict:
    """Image-level metrics plus slide-level accuracy (a slide counts only if every photo is right)."""
    y_true, y_pred, slides = map(np.asarray, (y_true, y_pred, slides))
    present = [c for c in CLASSES if c in set(y_true)]
    kw = dict(labels=present, average="macro", zero_division=0)
    ok = y_true == y_pred
    slide_ok = [bool(ok[slides == s].all()) for s in np.unique(slides)]
    out = dict(
        n_images=len(y_true), n_slides=len(slide_ok),
        accuracy=accuracy_score(y_true, y_pred),
        macro_precision=precision_score(y_true, y_pred, **kw),
        macro_recall=recall_score(y_true, y_pred, **kw),
        macro_f1=f1_score(y_true, y_pred, **kw),
        weighted_f1=f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0),
        slide_accuracy=float(np.mean(slide_ok)), slide_ci95=wilson(sum(slide_ok), len(slide_ok)),
        bneg_correct=int((ok & (y_true == "B_Negative")).sum()),
        bneg_images=int((y_true == "B_Negative").sum()),
        confusion=confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
        report=classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0))
    if well_prob is not None:
        p = np.asarray(well_prob)
        out["well_accuracy"] = float(((p >= 0.5) == np.asarray(well_true)).mean())
        # Does the uncertainty warning catch the mistakes?
        flagged = np.maximum(p, 1 - p).min(axis=1) < MIN_WELL_CONFIDENCE
        if warned is not None:  # reagent colour check of the same photos
            flagged |= np.asarray(warned, bool)
        out.update(n_errors=int((~ok).sum()), n_uncertain=int(flagged.sum()), errors_flagged=int((~ok & flagged).sum()),
                   confident_errors=int((~ok & ~flagged).sum()),
                   accuracy_when_certain=float(ok[~flagged].mean()) if (~flagged).any() else None)
    return out
