"""Classical models: per-well clumped/smooth classifiers and direct 8-class baselines."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import ML_FILES as FILES  # noqa: F401
from .config import SEED

try:
    from xgboost import XGBClassifier
except ImportError:  # keeps the package usable without XGBoost
    XGBClassifier = None

# One real well appears in many training slides, so its copies are each other's nearest
# neighbours. KNN needs a k above that count, and trees need leaves larger than one copy.
GRIDS = {
    "SVM (RBF)": [dict(C=c, gamma=g) for c in (1, 10) for g in ("scale", 0.003)],
    "KNN": [dict(n_neighbors=k, weights=w) for k in (15, 45, 101, 201) for w in ("uniform", "distance")],
    "Random Forest": [dict(max_features=m, min_samples_leaf=l) for m in ("sqrt", 0.3) for l in (5, 20)],
    "XGBoost": [dict(max_depth=d, learning_rate=r) for d in (3, 5) for r in (0.05, 0.15)],
}
if XGBClassifier is None:
    GRIDS.pop("XGBoost")


def make_model(name: str, calibration_folds=None, **params):
    """Scaling is inside the pipeline, so it is always fitted on training data only.

    SVM margins and boosted-tree scores are turned into probabilities with sigmoid (Platt)
    calibration on `calibration_folds`, a list of (train, test) index pairs.
    """
    if name == "SVM (RBF)":
        est = CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced", cache_size=300, **params),
                                     ensemble=False, cv=calibration_folds)
    elif name == "KNN":
        est = KNeighborsClassifier(n_jobs=6, **params)
    elif name == "Random Forest":
        est = RandomForestClassifier(300, class_weight="balanced", n_jobs=6, random_state=SEED, **params)
    elif name == "XGBoost":
        # Few features per split and a strong penalty: no single colour value can decide alone.
        est = XGBClassifier(n_estimators=200, subsample=0.8, colsample_bynode=0.2, min_child_weight=20, reg_lambda=10,
                            n_jobs=6, eval_metric="logloss", random_state=SEED, **params)
        if calibration_folds is not None:
            est = CalibratedClassifierCV(est, ensemble=False, cv=calibration_folds)
    else:
        raise KeyError(name)
    return make_pipeline(StandardScaler(), est)


def predict_wells(model, feats: np.ndarray) -> np.ndarray:
    """(n, 3, d) features -> (n, 3) clumping probabilities."""
    n, r, d = feats.shape
    return model.predict_proba(feats.reshape(-1, d))[:, 1].reshape(n, r)


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_model(name: str, params: dict, x, y, groups=None):
    """Fit one model. `groups` (capture group of each well) keeps all copies of a slide in one
    calibration fold; otherwise a model would be calibrated on wells it has already seen and
    would be too confident about borderline ones."""
    folds = None
    if name in ("SVM (RBF)", "XGBoost") and groups is not None:
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x, y, groups))
    model = make_model(name, folds, **params).fit(x, y)
    if folds:
        model[-1].cv = None  # the indices are not needed any more; keeps the saved file small
    return model


def tune(name: str, x, y, x_val, y_val, groups=None):
    """Pick hyper-parameters by validation log-loss; returns (model, params, val_loss)."""
    best = None
    for params in GRIDS[name]:
        m = fit_model(name, params, x, y, groups)
        loss = log_loss(predict_wells(m, x_val), y_val)
        if best is None or loss < best[2] - 1e-9:
            best = (m, params, loss)
    return best
