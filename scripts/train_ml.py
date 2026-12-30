"""Train the classical models on the 8,000 balanced slides; grouped CV; reproduce M2; run the B- ablation."""
import time

import _common
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import ml_models as ml
from src.augmentation import recombine_slides
from src.config import MODELS_DIR, SEED
from src.dataset import load_crops, reagent_warnings, states_of
from src.evaluation import evaluate, groups_from_probs
from src.features_cache import load_features, load_fold_features, load_training_features, well_training_set
from src.synthesis import fold_plan, fold_split, load_patches, plan_labels, read_manifest

df, ann, det, ious = load_crops()
F = load_features(ann, det)
plan = read_manifest()
XT = load_training_features(plan)  # features of the saved training slides
plans = [fold_plan(df, k) for k in range(5)]
XF = load_fold_features(plans, load_patches(df))
flat = lambda a: a.reshape(-1, a.shape[-1])
cls, slide, fold = df.cls.values, df.slide.values, df.fold.values
y = states_of(cls)
ix = {s: np.flatnonzero(df.split == s) for s in ("train", "val", "test")}
res = {}


W = {"ann": reagent_warnings(ann), "det": reagent_warnings(det)}


def score(p, idx, crops="ann"):
    return evaluate(cls[idx], groups_from_probs(p), slide[idx], y[idx], p, W[crops][idx])


# 1. Four tuned well classifiers: fixed split (saved for the app) and grouped 5-fold CV. Every
#    fold has its own 1,000 slides per class, built only from that fold's training photos.
MODELS_DIR.mkdir(exist_ok=True)
for name in ml.GRIDS:
    t0 = time.time()
    t, g = (a.reshape(-1) for a in plan_labels(plan))
    model, params, vloss = ml.tune(name, flat(XT), t, F["ann"][ix["val"]], y[ix["val"]], g)
    joblib.dump(model, MODELS_DIR / ml.FILES[name], compress=3)
    p_ann = ml.predict_wells(model, F["ann"][ix["test"]])
    p_det = ml.predict_wells(model, F["det"][ix["test"]])
    oof = np.zeros((len(df), 3))
    for k in range(5):
        _, va, te = fold_split(df, k)
        tk, gk = (a.reshape(-1) for a in plan_labels(plans[k]))
        oof[te] = ml.predict_wells(ml.tune(name, flat(XF[k]), tk, F["ann"][va], y[va], gk)[0], F["ann"][te])
    res[name] = dict(kind="ML", params=params, val_loss=vloss, n_train_slides=len(plan), n_train_wells=len(t),
                     test=score(p_ann, ix["test"]), test_end_to_end=score(p_det, ix["test"], "det"),
                     cv=score(oof, np.arange(len(df))), oof=oof.tolist(),
                     test_probs=p_det.tolist(), cv_errors=df.image[groups_from_probs(oof) != cls].tolist())
    c = res[name]["cv"]
    print(f"{name:14s} {params} test={res[name]['test']['accuracy']:.4f} e2e={res[name]['test_end_to_end']['accuracy']:.4f} "
          f"cv={c['accuracy']:.4f} cvF1={c['macro_f1']:.4f} B-={c['bneg_correct']}/4 flagged={c['n_uncertain']} "
          f"confident errors={c['confident_errors']} {time.time()-t0:.0f}s", flush=True)
_common.save_json("model_comparison/ml_results.json", res)

# 2. Milestone 2 baselines: same recipe as M2, then the same models without slide leakage.
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=cls, random_state=SEED)
m2 = dict(test_images_whose_slide_is_in_train=int(np.isin(slide[te], slide[tr]).sum()), n_test=len(te), rows=[])
for feat in ("rgb", "rgb_clahe"):
    x = F[feat].reshape(len(df), -1)
    for nm, est in (("SVM (RBF)", lambda: SVC()), ("KNN (k=5)", lambda: KNeighborsClassifier(5))):
        fit = lambda a: make_pipeline(StandardScaler(), est()).fit(x[a], cls[a])
        r1 = evaluate(cls[te], fit(tr).predict(x[te]), slide[te])
        o = np.empty(len(df), object)
        for k in range(5):
            o[fold == k] = fit(fold != k).predict(x[fold == k])
        r2 = evaluate(cls, o, slide)
        m2["rows"].append(dict(features=feat, model=nm, random_split_accuracy=r1["accuracy"], grouped_cv_accuracy=r2["accuracy"],
                               random_split_macro_f1=r1["macro_f1"], grouped_cv_macro_f1=r2["macro_f1"], grouped_cv_bneg=r2["bneg_correct"]))
        print("M2", m2["rows"][-1])
_common.save_json("model_comparison/m2_reproduction.json", m2)

# 3. B- ablation: direct 8-class SVM on the three concatenated wells, grouped 5-fold CV.
n = len(df)
full, aug = F["ann"].reshape(n, -1), F["aug"].transpose(0, 2, 1, 3).reshape(n, F["aug"].shape[2], -1)
abl = []


def direct(label, how, weight=None):
    o = np.empty(n, object)
    for k in range(5):
        a, rng = np.flatnonzero(fold != k), np.random.default_rng(SEED + k)
        X, T = [full[a]], [cls[a]]
        top = max((cls[a] == c).sum() for c in set(cls[a]))
        if how == "augment":
            for c in set(cls[a]):
                pool = a[cls[a] == c]
                pick = rng.choice(pool, top - len(pool))
                X.append(aug[pick, rng.integers(0, aug.shape[1], len(pick))]); T.append(cls[pick])
        elif how == "recombine":
            tri, names = recombine_slides(cls[a], top, rng)
            X.append(np.concatenate([F["ann"][a[tri[:, r]], r] for r in range(3)], 1)); T.append(names)
        m = make_pipeline(StandardScaler(), SVC(C=10, class_weight=weight)).fit(np.concatenate(X), np.concatenate(T))
        o[fold == k] = m.predict(full[fold == k])
    r = evaluate(cls, o, slide)
    abl.append(dict(strategy=label, accuracy=r["accuracy"], macro_f1=r["macro_f1"], macro_recall=r["macro_recall"],
                    bneg_correct=r["bneg_correct"]))
    print("ABL", abl[-1])


direct("No balancing", None)
direct("Class weights", None, "balanced")
direct("Image augmentation + oversampling", "augment", "balanced")
direct("Real-well recombination", "recombine", "balanced")
# The same well-level SVM on the small training set of the previous version, as a reference.
prev = np.zeros((n, 3))
for k in range(5):
    a, va, te = fold_split(df, k)
    xk, tk = well_training_set(F, y, a, np.random.default_rng(SEED + k))
    prev[te] = ml.predict_wells(ml.tune("SVM (RBF)", xk, tk, F["ann"][va], y[va])[0], F["ann"][te])
r = score(prev, np.arange(n))
abl.append(dict(strategy="Well-level SVM, oversampled wells (previous version)", accuracy=r["accuracy"], macro_f1=r["macro_f1"],
                macro_recall=r["macro_recall"], bneg_correct=r["bneg_correct"]))
print("ABL", abl[-1])
s = res["SVM (RBF)"]["cv"]
abl.append(dict(strategy="Well-level SVM, 1,000 slides per class (chosen)", accuracy=s["accuracy"], macro_f1=s["macro_f1"],
                macro_recall=s["macro_recall"], bneg_correct=s["bneg_correct"]))
_common.save_json("model_comparison/bneg_ablation.json", abl)

# 4. Does CLAHE help the well classifier? Same SVM, same folds, raw vs CLAHE crops.
out = {}
for key in ("ann", "clahe"):
    o = np.zeros((n, 3))
    for k in range(5):
        a = fold != k
        m = ml.make_model("SVM (RBF)", C=10).fit(F[key][a].reshape(-1, F[key].shape[-1]), y[a].reshape(-1))
        o[fold == k] = ml.predict_wells(m, F[key][fold == k])
    r = evaluate(cls, groups_from_probs(o), slide, y, o)
    out["CLAHE" if key == "clahe" else "raw"] = dict(accuracy=r["accuracy"], well_accuracy=r["well_accuracy"])
print("CLAHE", out)
_common.save_json("model_comparison/clahe_ablation.json", out)
