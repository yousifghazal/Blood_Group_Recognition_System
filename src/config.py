"""Shared constants and path discovery."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
CACHE_DIR = ROOT / "data" / "cache"
# 750 MB of temporary pixels, rebuilt when missing. Kept out of the project so OneDrive does not upload it.
PATCH_FILE = Path(tempfile.gettempdir()) / "bgrs_cache" / "patches.npy"
TRAIN_DIR = ROOT / "data" / "train_balanced"  # generated: one folder per class plus manifest.csv
TRAIN_PER_CLASS = 1000

# Same class names and order as the Milestone 2 notebook.
CLASSES = ["A_Positive", "A_Negative", "B_Positive", "B_Negative",
           "AB_Positive", "AB_Negative", "O_Positive", "O_Negative"]
DISPLAY = {c: c.replace("_Positive", "+").replace("_Negative", "-") for c in CLASSES}
REAGENTS = ["Anti-A", "Anti-B", "Anti-D"]  # YOLO class ids 0, 1, 2
# In these two photos the yellow Anti-B drop is annotated as Anti-D and the clear Anti-D drop as
# Anti-B. Both are clumped, so the class is right, but the wells must not enter the wrong pool.
SWAPPED_BD_LABELS = {"B_Positive_065", "B_Positive_066"}
CROP_SIZE = 128
SEED = 42
ML_FILES = {"SVM (RBF)": "svm_model.joblib", "KNN": "knn_model.joblib", "Random Forest": "random_forest_model.joblib",
            "XGBoost": "xgboost_model.joblib"}
DL_FILES = {"Custom CNN": "cnn_model.pt", "MobileNetV2": "mobilenetv2_model.pt"}
DISCLAIMER = ("Academic prototype - experimental output only. Not a certified medical "
              "device; never use it for transfusion or any other medical decision.")


def find_dataset() -> tuple[Path, Path]:
    """Return (images_root, labels_root), searching BGRS_DATA then ./data."""
    base = Path(os.environ.get("BGRS_DATA", ROOT / "data"))
    images = labels = None
    generated = {TRAIN_DIR.name, CACHE_DIR.name}  # never mistake generated slides for the originals
    folders = []
    for root, dirs, _ in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in generated and d not in CLASSES)
        folders.append(Path(root))
    for d in folders:
        if all((d / c).is_dir() for c in CLASSES):
            if images is None and any((d / CLASSES[0]).glob("*.jpg")):
                images = d
            if labels is None and any((d / CLASSES[0]).glob("*_*.txt")):
                labels = d
    if images is None or labels is None:
        raise FileNotFoundError(
            f"Dataset not found under '{base}'. Extract the zip (and the two zips inside it) "
            "there, or set the BGRS_DATA environment variable.")
    return images, labels


def reagent_states(cls: str) -> list[int]:
    """Expected [Anti-A, Anti-B, Anti-D] clumping (1 = clumped) for a class name."""
    abo, rh = cls.split("_")
    return [int("A" in abo), int("B" in abo), int(rh == "Positive")]
