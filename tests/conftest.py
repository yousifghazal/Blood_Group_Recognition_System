import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SAMPLES = ROOT / "app" / "samples"  # one held-out test slide per blood group


@pytest.fixture(scope="session")
def slide():
    from src.preprocessing import load_image
    return load_image(SAMPLES / "B_Negative.jpg")


@pytest.fixture
def rng():
    return np.random.default_rng(0)
