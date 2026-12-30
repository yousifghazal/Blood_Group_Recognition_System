"""Reads the saved result files; the app, reports and slides all use these numbers."""
from __future__ import annotations

import json

import pandas as pd

from .config import REPORTS_DIR

MC = REPORTS_DIR / "model_comparison"


def load_json(rel: str):
    p = REPORTS_DIR / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def all_models() -> dict[str, dict]:
    """{model: {kind, test, test_end_to_end, cv?, history?}} from what has really been run."""
    out = dict(load_json("model_comparison/ml_results.json") or {})
    for name, slug in (("Custom CNN", "cnn"), ("MobileNetV2", "mobilenetv2")):
        r = load_json(f"model_comparison/{slug}_test.json")
        if r:
            out[name] = {**r, **(load_json(f"model_comparison/{slug}_cv.json") or {})}
    return out


def ranking(models: dict[str, dict]) -> list[str]:
    """Best first: grouped-CV accuracy, then macro F1. Test results are never used to choose."""
    return sorted((n for n in models if "cv" in models[n]), key=lambda n: (-models[n]["cv"]["accuracy"], -models[n]["cv"]["macro_f1"]))


def checkers(models: dict[str, dict]) -> dict[str, str]:
    """{model: the best-ranked model of the other family}, which gives the second opinion."""
    order = ranking(models)
    out = {}
    for n in models:
        other = [m for m in order if models[m]["kind"] != models[n]["kind"]]
        if other:
            out[n] = other[0]
    return out


def comparison_table() -> pd.DataFrame:
    rows = []
    for name, r in all_models().items():
        cv, t, e, u = r.get("cv"), r["test"], r["test_end_to_end"], (r.get("cross_check") or {}).get("cv", {})
        rows.append({"Model": name, "Type": r["kind"],
                     "CV accuracy": cv and cv["accuracy"], "CV precision": cv and cv["macro_precision"],
                     "CV recall": cv and cv["macro_recall"], "CV F1": cv and cv["macro_f1"],
                     "CV group accuracy": cv and cv["slide_accuracy"], "CV B- correct": cv and f"{cv['bneg_correct']}/4",
                     "CV photos with warning": u.get("n_uncertain"), "CV errors without warning": u.get("confident_errors"),
                     "Test accuracy": t["accuracy"], "Test F1": t["macro_f1"],
                     "End-to-end test accuracy": e["accuracy"], "End-to-end test F1": e["macro_f1"]})
    return pd.DataFrame(rows)
