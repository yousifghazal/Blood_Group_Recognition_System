"""Turn the saved results into figures, balancing data, app assets and text reports."""
import _common
import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.classification_logic import decide, second_opinion, states_to_group  # noqa: E402
from src.config import CLASSES, DISPLAY, REAGENTS, REPORTS_DIR, ROOT, SEED, TRAIN_DIR  # noqa: E402
from src.dataset import load_crops, states_of  # noqa: E402
from src.feature_extraction import check_reagents  # noqa: E402
from src.preprocessing import clahe_normalize, load_image, read_yolo_boxes, resize_to_width  # noqa: E402
from src.results import all_models, comparison_table, load_json  # noqa: E402
from src.synthesis import WELL, WELL_KEYS, read_manifest  # noqa: E402

INK, MUTED, LINE, ROSE, TEAL = "#0F172A", "#475569", "#E2E8F0", "#E11D48", "#0D9488"
plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#CBD5E1", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": LINE,
                     "axes.axisbelow": True, "xtick.bottom": False, "ytick.left": False, "savefig.dpi": 170, "savefig.bbox": "tight",
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
DA, CM, TC, MC = (REPORTS_DIR / d for d in ("dataset_analysis", "confusion_matrices", "training_curves", "model_comparison"))
for p in (DA, CM, TC, MC, ROOT / "app/assets", ROOT / "app/samples"):
    p.mkdir(parents=True, exist_ok=True)


def save(fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("saved", path.relative_to(ROOT))


def grouped(ax, labels, a, b, na, nb, fmt="{:.0f}"):
    x = np.arange(len(labels))
    for off, v, n, c in ((-.2, a, na, ROSE), (.2, b, nb, TEAL)):
        bars = ax.bar(x + off, v, .37, color=c, label=n)
        ax.bar_label(bars, [fmt.format(i) for i in v], padding=2, fontsize=9, color=MUTED)
    ax.set_xticks(x, labels)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0)


df, ann, det, ious = load_crops()
cls, y = df.cls.values, states_of(df.cls.values)
tr = np.flatnonzero(df.split == "train")
names = [DISPLAY[c] for c in CLASSES]
plan = read_manifest()
balancing = load_json("dataset_analysis/balancing.json")

# Class distribution and balancing.
fig, ax = plt.subplots(figsize=(9, 3.8))
grouped(ax, names, [(cls == c).sum() for c in CLASSES], [df[cls == c].slide.nunique() for c in CLASSES], "Photos", "Independent capture groups")
save(fig, DA / "class_distribution.png")

wells, slides = balancing["wells"], balancing["slides"]
for data, key, f, labels in ((wells, "stratum", "balancing_wells.png", None), (slides, "group", "balancing_slides.png", names)):
    d = pd.DataFrame(data).pivot(index=key, columns="stage", values="n")
    d = d.loc[labels or list(dict.fromkeys(w[key] for w in data))]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    grouped(ax, [i.replace(" ", "\n") for i in d.index], d.Before, d.After, "Real training photos", "Balanced training set (1,000 slides per group)")
    save(fig, DA / f)

def read_slide(file):
    return cv2.cvtColor(cv2.imread(str(TRAIN_DIR / file)), cv2.COLOR_BGR2RGB)


def bare(ax):
    ax.set(xticks=[], yticks=[]); ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


short = lambda i: i.replace("_Positive_", "+ ").replace("_Negative_", "- ")

# B- training slides: every well is real and comes from another blood group.
fig, axes = plt.subplots(3, 2, figsize=(11, 5.9))
for ax, row in zip(axes.ravel(), plan[plan.cls == "B_Negative"].sample(6, random_state=SEED).itertuples()):
    ax.imshow(read_slide(row.file)); bare(ax)
    for r, k in enumerate(WELL_KEYS):
        ax.text((r + .5) * WELL, WELL + 10, f"{REAGENTS[r]} from {short(getattr(row, f'image_{k}'))}", ha="center", va="top", fontsize=8.5, color=MUTED)
fig.subplots_adjust(wspace=.05, hspace=.2)
save(fig, DA / "bneg_augmentation.png")

# Three random training slides of every blood group.
fig, axes = plt.subplots(8, 3, figsize=(10.5, 9.6))
for i, c in enumerate(CLASSES):
    for ax, f in zip(axes[i], plan[plan.cls == c].sample(3, random_state=SEED).file):
        ax.imshow(read_slide(f)); bare(ax)
    axes[i, 0].set_ylabel(DISPLAY[c], rotation=0, ha="right", va="center", color=INK, fontsize=13)
fig.subplots_adjust(wspace=.03, hspace=.05)
save(fig, DA / "training_examples.png")

# Preprocessing walk-through on a training slide.
row = df[(df.split == "train") & (cls == "A_Positive")].iloc[0]
rgb = resize_to_width(load_image(row.path))
view = rgb.copy()
for x1, y1, x2, y2 in read_yolo_boxes(row.label, view.shape[1], view.shape[0]).values():
    cv2.rectangle(view, (x1, y1), (x2, y2), (225, 29, 72), 6)
fig = plt.figure(figsize=(11, 3.4)); gs = fig.add_gridspec(2, 6)
panels = [(gs[:, :3], view, "Slide with the three wells")]
for i in range(3):
    panels += [(gs[0, 3 + i], ann[row.name, i], REAGENTS[i]), (gs[1, 3 + i], clahe_normalize(ann[row.name, i]), "after CLAHE")]
for g, im, t in panels:
    ax = fig.add_subplot(g); ax.imshow(im); ax.set_axis_off(); ax.set_title(t, fontsize=11)
save(fig, DA / "preprocessing.png")

# App assets: real training wells for the home page and one held-out slide per class.
for r in range(3):
    for s in (0, 1):
        pool = [i for i in tr if y[i, r] == s]
        cv2.imwrite(str(ROOT / f"app/assets/well_{r}_{s}.jpg"),
                    cv2.cvtColor(cv2.resize(ann[pool[len(pool) // 3], r], (320, 320), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR))
for c in CLASSES:
    p = df[(df.split == "test") & (cls == c)].iloc[0].path
    cv2.imwrite(str(ROOT / f"app/samples/{c}.jpg"), cv2.cvtColor(resize_to_width(load_image(p), 1400), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

# Model figures.
models, table = all_models(), comparison_table()
table.to_csv(MC / "comparison.csv", index=False)
fig, ax = plt.subplots(figsize=(9.5, 3.9))
cv_ = [100 * (v or np.nan) for v in table["CV accuracy"]]
grouped(ax, list(table.Model), cv_, 100 * table["End-to-end test accuracy"], "Grouped 5-fold CV", "Held-out test, end-to-end", "{:.1f}%")
ax.set_ylim(0, 112); ax.set_ylabel("Accuracy (%)")
save(fig, MC / "model_comparison.png")


def matrix(m, path, title):
    m = np.array(m)
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("t", ["#F1F5F9", "#0F766E"]))
    for i in range(8):
        for j in range(8):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else INK)
    ax.set(xticks=range(8), yticks=range(8), xticklabels=names, yticklabels=names, xlabel="Predicted", ylabel="Actual")
    ax.set_title(title, fontsize=11); ax.grid(False); ax.spines["bottom"].set_visible(False)
    save(fig, path)


slug = lambda n: n.lower().replace(" (rbf)", "").replace(" ", "_")
reports = []
for n, r in models.items():
    for key, label in (("cv", "grouped 5-fold CV"), ("test_end_to_end", "held-out test, end-to-end")):
        if key in r:
            matrix(r[key]["confusion"], CM / f"{slug(n)}_{key}.png", f"{n}: {label}")
            reports.append(f"## {n}: {label}\n\n" + pd.DataFrame(
                [[DISPLAY[c], *(f"{r[key]['report'][c][k]:.3f}" for k in ("precision", "recall", "f1-score")), int(r[key]["report"][c]["support"])] for c in CLASSES],
                columns=["Group", "Precision", "Recall", "F1", "Photos"]).pipe(lambda d: "| " + " | ".join(d.columns) + " |\n|---|---|---|---|---|\n" + "\n".join("| " + " | ".join(map(str, v)) + " |" for v in d.values)))
    if r.get("history"):
        h = pd.DataFrame(r["history"])
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for ax, k, t in zip(axes, ("loss", "acc"), ("Loss", "Well accuracy")):
            for s, c, lab in (("train", ROSE, "Training"), ("val", TEAL, "Validation")):
                ax.plot(h.epoch, h[f"{s}_{k}"], color=c, lw=2, marker="o", ms=4, label=lab)
            ax.set(title=t, xlabel="Epoch", xticks=h.epoch); ax.legend(frameon=False)
        save(fig, TC / f"{slug(n)}.png")
(CM / "classification_reports.md").write_text("# Classification reports\n\n" + "\n\n".join(reports) + "\n", encoding="utf-8")

# Error analysis: every photo that any model got wrong in cross-validation.
errs = {}
for n, r in models.items():
    for i in r.get("cv_errors", []):
        errs.setdefault(i, []).append(n)
te = np.flatnonzero(df.split == "test")
e2e = {n: [(df.image[i], DISPLAY[states_to_group(*(np.array(p) >= .5))]) for i, p in zip(te, r["test_probs"])
           if states_to_group(*(np.array(p) >= .5)) != cls[i]] for n, r in models.items()}


def reading(image, name):
    """What a user would see for one photo: group, weakest well and whether a warning is shown."""
    k, other = row_of[image], models[name]["cross_check"]["checker"]
    p = models[name]["oof"][k]
    d = decide(p, warnings=[*check_reagents(ann[k]), *second_opinion(p, models[other]["oof"][k], other)])
    return dict(predicted=DISPLAY[d.group], correct=d.group == cls[df.image == image][0], lowest_confidence=round(min(d.well_confidence), 3),
                uncertain=d.uncertain)


row_of = {i: k for k, i in enumerate(df.image)}
KNOWN = {"B_Positive_010": "Very fine clumping", "A_Positive_001": "One large clump in clear reagent", "B_Positive_066": "Swapped, unusual reagent colour"}
details = {i: {n: reading(i, n) for n, r in models.items() if r.get("cross_check")} for i in {*errs, *KNOWN}}
_common.save_json("model_comparison/error_analysis.json", dict(
    cv_errors=errs, end_to_end_test_errors=e2e,
    known_cases=[dict(image=i, problem=t, readings=details[i]) for i, t in KNOWN.items()],
    cv_error_details={i: {n: details[i][n] for n in v} for i, v in errs.items()}))
if errs:
    top_e = sorted(errs, key=lambda i: -len(errs[i]))[:6]
    fig, axes = plt.subplots(3, len(top_e), figsize=(1.9 * len(top_e), 5.6), squeeze=False)
    for k, i in enumerate(top_e):
        j = int(np.flatnonzero(df.image == i)[0])
        for r in range(3):
            axes[r, k].imshow(ann[j, r]); axes[r, k].set(xticks=[], yticks=[]); axes[r, k].grid(False)
            if k == 0:
                axes[r, 0].set_ylabel(REAGENTS[r], color=INK)
        axes[0, k].set_title(f"{i.replace('_Positive', '+').replace('_Negative', '-')}\n{len(errs[i])} of {len(models)} wrong", fontsize=10)
    save(fig, MC / "error_examples.png")

print("CV errors:", {k: len(v) for k, v in errs.items()}, "| e2e errors:", {k: v for k, v in e2e.items() if v})
