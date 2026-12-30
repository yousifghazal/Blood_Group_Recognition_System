"""End-to-end prediction used by the web app, the tests and the notebook."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .classification_logic import Decision, decide, second_opinion
from .config import DL_FILES, ML_FILES, MODELS_DIR
from .feature_extraction import check_reagents, extract_features
from .preprocessing import resize_to_width
from .roi_extraction import crop_well, detect_wells
from .runtime import full_speed

full_speed()  # the web app usually runs behind the browser window


@dataclass
class Prediction:
    model: str
    decision: Decision
    p_clumped: list[float]
    boxes: list[tuple[int, int, int, int]]
    crops: np.ndarray
    image: np.ndarray
    seconds: float


def available_models() -> list[str]:
    return [n for n, f in {**ML_FILES, **DL_FILES}.items() if (MODELS_DIR / f).exists()]


def default_model() -> str:
    names = available_models()
    if not names:
        raise FileNotFoundError(f"No trained models in {MODELS_DIR}. Run scripts/train_ml.py and train_dl.py.")
    meta = MODELS_DIR / "metadata.json"
    chosen = json.loads(meta.read_text()).get("default_model") if meta.exists() else None
    return chosen if chosen in names else names[0]


def checker_for(name: str) -> str | None:
    """The model that gives the second opinion on `name` (written by evaluate_end_to_end.py)."""
    meta = MODELS_DIR / "metadata.json"
    other = json.loads(meta.read_text()).get("checkers", {}).get(name) if meta.exists() else None
    return other if other in available_models() else None


@lru_cache(maxsize=8)
def load_model(name: str):
    # Heavy libraries load only when a model needs them, so web pages open quickly.
    if name in ML_FILES:
        import joblib
        return joblib.load(MODELS_DIR / ML_FILES[name])
    if name in DL_FILES:
        from .deep_learning import load_model as load_network
        return load_network(name, MODELS_DIR / DL_FILES[name])
    raise KeyError(f"Unknown model '{name}'")


def predict_probabilities(name: str, crops: np.ndarray) -> np.ndarray:
    """(n, 3, H, W, 3) crops -> (n, 3) clumping probabilities, for any saved model."""
    model = load_model(name)
    if name in DL_FILES:
        from .deep_learning import predict_crops
        return predict_crops(model, crops)
    from .ml_models import predict_wells
    return predict_wells(model, np.stack([[extract_features(c) for c in s] for s in crops]))


def predict_slide(rgb: np.ndarray, model: str | None = None, cross_check: bool = True) -> Prediction:
    """RGB slide photo -> detected wells -> clumping probabilities -> blood group.

    `model` alone decides the group. With `cross_check`, a second model can only add a warning.
    """
    model = model or default_model()
    t0 = time.perf_counter()
    img = resize_to_width(rgb)
    boxes = detect_wells(img)
    crops = np.stack([crop_well(img, b) for b in boxes])
    p = predict_probabilities(model, crops[None])[0]
    warnings = check_reagents(crops)
    other = checker_for(model) if cross_check else None
    if other:
        warnings += second_opinion(p, predict_probabilities(other, crops[None])[0], other)
    return Prediction(model, decide(p, warnings=warnings), [float(v) for v in p], boxes, crops, img, time.perf_counter() - t0)
