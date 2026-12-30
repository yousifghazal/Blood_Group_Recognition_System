import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import REPORTS_DIR  # noqa: E402
from src.runtime import full_speed  # noqa: E402

full_speed()


def save_json(name, obj):
    p = REPORTS_DIR / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("saved", p.relative_to(REPORTS_DIR.parent))
