"""Final scoring, after all models are trained.

1. Re-score every saved model on the held-out test photos with automatic well detection.
2. Rank the models by cross-validation, choose the app's default model and pair each model
   with the best model of the other family for a second opinion.
3. Measure how many errors reach the user without an uncertainty warning.
"""
import json

import _common
import numpy as np

from src import ml_models as ml
from src.classification_logic import second_opinion
from src.config import DL_FILES, MODELS_DIR
from src.dataset import load_crops, reagent_warnings, states_of
from src.evaluation import evaluate, groups_from_probs
from src.features_cache import load_features
from src.inference import available_models, load_model, predict_probabilities
from src.results import all_models, checkers, ranking

SLUGS = {n: f.split("_model")[0] for n, f in DL_FILES.items()}
MC = _common.REPORTS_DIR / "model_comparison"
KEYS = ("n_images", "n_errors", "n_uncertain", "errors_flagged", "confident_errors", "accuracy_when_certain")

df, ann, det, _ = load_crops()
te = np.flatnonzero(df.split == "test")
cls, slide, y = df.cls.values, df.slide.values, states_of(df.cls.values)
warned = {"test": reagent_warnings(ann), "test_end_to_end": reagent_warnings(det)}
F = load_features(ann, det)

results = {"ml": json.loads((MC / "ml_results.json").read_text())}
results.update({n: json.loads((MC / f"{s}_test.json").read_text()) for n, s in SLUGS.items() if (MC / f"{s}_test.json").exists()})
get = lambda n: results["ml"][n] if n in ml.FILES else results[n]


def save():
    for n, r in results.items():
        _common.save_json("model_comparison/ml_results.json" if n == "ml" else f"model_comparison/{SLUGS[n]}_test.json", r)


for name in available_models():
    r = get(name)
    for key, feats, crops in (("test", F["ann"], ann), ("test_end_to_end", F["det"], det)):
        p = ml.predict_wells(load_model(name), feats[te]) if name in ml.FILES else predict_probabilities(name, crops[te])
        r[key] = evaluate(cls[te], groups_from_probs(p), slide[te], y[te], p, warned[key][te])
    r["test_probs"] = p.tolist()
save()

models = all_models()
rank, pairs = ranking(models), checkers(models)
(MODELS_DIR / "metadata.json").write_text(json.dumps(dict(
    default_model=rank[0], selected_by="grouped 5-fold CV accuracy, then macro F1", ranking=rank, checkers=pairs), indent=1))


def with_second_opinion(name, key, idx, reagent):
    p, q = np.array(models[name][key]), np.array(models[pairs[name]][key])
    extra = np.array([bool(second_opinion(a, b, pairs[name])) for a, b in zip(p, q)])
    m = evaluate(cls[idx], groups_from_probs(p), slide[idx], y[idx], p, reagent[idx] | extra)
    return {k: m[k] for k in KEYS}


for name in models:
    if name in pairs and "oof" in models[name] and "oof" in models[pairs[name]]:
        get(name)["cross_check"] = dict(checker=pairs[name], cv=with_second_opinion(name, "oof", np.arange(len(df)), warned["test"]),
                                        test_end_to_end=with_second_opinion(name, "test_probs", te, warned["test_end_to_end"]))
save()
for name in models:
    e, c = get(name)["test_end_to_end"], get(name).get("cross_check", {})
    print(f"{name:14s} end-to-end {e['accuracy']:.4f}  B- {e['bneg_correct']}/4  "
          + "  ".join(f"{k}: warnings {c[k]['n_uncertain']}, errors {c[k]['n_errors']}, without warning {c[k]['confident_errors']}"
                      for k in ("cv", "test_end_to_end") if c))
print("default model:", rank[0], "| second opinions:", pairs)
