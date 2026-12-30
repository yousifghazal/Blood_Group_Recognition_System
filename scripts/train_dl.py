"""Train one network on the 8,000 balanced slides, or run grouped 5-fold CV with --cv.

Usage: python scripts/train_dl.py "Custom CNN" [--cv]
       python scripts/train_dl.py MobileNetV2 [--cv]
"""
import sys
import time

import _common
import numpy as np
import torch

from src import deep_learning as dl
from src.config import MODELS_DIR
from src.dataset import load_crops, reagent_warnings, states_of
from src.evaluation import evaluate, groups_from_probs
from src.synthesis import fold_plan, fold_split, load_patches, plan_labels, read_manifest, rendered_crops, training_crops

name, cv = sys.argv[1], "--cv" in sys.argv
torch.set_num_threads(6)
df, ann, det, _ = load_crops()
cls, slide, fold = df.cls.values, df.slide.values, df.fold.values
y = states_of(cls)
ix = {s: np.flatnonzero(df.split == s) for s in ("train", "val", "test")}
score = lambda p, i, crops=ann: evaluate(cls[i], groups_from_probs(p), slide[i], y[i], p, reagent_warnings(crops[i]))
slug = dl.FILES[name].split("_model")[0]

t0 = time.time()
if not cv:
    plan = read_manifest()
    model, hist = dl.train_model(name, training_crops(plan), plan_labels(plan)[0], ann[ix["val"]], y[ix["val"]])
    dl.save_model(model, MODELS_DIR / dl.FILES[name])
    pa, pd_ = dl.predict_crops(model, ann[ix["test"]]), dl.predict_crops(model, det[ix["test"]])
    r = dict(kind="DL", n_train_slides=len(plan), n_train_wells=3 * len(plan), history=hist, train_seconds=time.time() - t0, device=str(dl.DEVICE),
             n_params=sum(p.numel() for p in model.parameters()), test=score(pa, ix["test"]),
             test_end_to_end=score(pd_, ix["test"], det), test_probs=pd_.tolist())
    print(name, "test", r["test"]["accuracy"], "e2e", r["test_end_to_end"]["accuracy"], r["test"]["well_accuracy"])
    _common.save_json(f"model_comparison/{slug}_test.json", r)
else:
    patches = load_patches(df)
    oof = np.zeros((len(df), 3))
    for k in range(5):
        _, va, te = fold_split(df, k)
        plan = fold_plan(df, k)  # 1,000 slides per class from this fold's training photos only
        m, h = dl.train_model(name, rendered_crops(plan, patches), plan_labels(plan)[0], ann[va], y[va], log=lambda s: None)
        oof[te] = dl.predict_crops(m, ann[te])
        print(name, "fold", k, "acc", (groups_from_probs(oof[te]) == cls[te]).mean(), f"{len(h)} epochs {time.time()-t0:.0f}s", flush=True)
    r = dict(cv=score(oof, np.arange(len(df))), cv_errors=df.image[groups_from_probs(oof) != cls].tolist(), oof=oof.tolist())
    print(name, "CV", r["cv"]["accuracy"], r["cv"]["macro_f1"], "B-", r["cv"]["bneg_correct"])
    _common.save_json(f"model_comparison/{slug}_cv.json", r)
