"""Build everything that training needs, in this order:

1. index the 565 photos and group them into capture groups,
2. split whole groups into train / validation / test (before anything is generated),
3. detect and crop the wells,
4. write 1,000 balanced training slides per blood group (8,000) from TRAINING wells only,
5. cache features, including one balanced set per cross-validation fold.

Usage: python scripts/prepare_data.py [--zip "path/to/Blood group slide image dataset.zip"]
"""
import argparse
import io
import zipfile
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import pandas as pd

from src.config import CLASSES, DISPLAY, REAGENTS, ROOT, TRAIN_DIR, TRAIN_PER_CLASS, find_dataset, reagent_states
from src.dataset import load_crops, states_of
from src.features_cache import load_features, load_fold_features, load_training_features
from src.synthesis import fold_plan, load_patches, plan_training_set, read_manifest, stratum_counts, write_training_set


def extract(zip_path: Path):
    """Unpack the dataset zip and the two zips inside it into data/raw."""
    out = (ROOT / "data" / "raw").resolve()
    with zipfile.ZipFile(zip_path) as outer:
        for item in outer.namelist():
            if not item.lower().endswith(".zip"):
                continue
            target = out / Path(item).stem.lower().replace(" ", "_")
            with zipfile.ZipFile(io.BytesIO(outer.read(item))) as inner:
                if any(not (target / n).resolve().is_relative_to(target) for n in inner.namelist()):
                    raise ValueError(f"Unsafe path inside {item}")
                inner.extractall(target)
    print("extracted to", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="dataset zip; only needed when data/ does not hold the photos yet")
    args = ap.parse_args()
    if args.zip:
        try:
            find_dataset()
            print("dataset already extracted, zip not used")
        except FileNotFoundError:
            extract(args.zip)

    df, ann, det, ious = load_crops(use_cache=False)
    df[["image", "cls", "slide", "split", "fold"]].rename(columns={"slide": "capture_group"}).to_csv(
        _common.REPORTS_DIR / "dataset_analysis" / "splits.csv", index=False)
    report_dataset(df, ious)

    train = np.flatnonzero(df.split == "train")
    patches = load_patches(df, use_cache=False)
    write_training_set(patches, plan_training_set(df, train))
    plan = read_manifest()
    assert set(df.split[np.unique(plan[["src_a", "src_b", "src_d"]])]) == {"train"}, "leak: a non-training photo was used"
    assert (plan.cls.value_counts() == TRAIN_PER_CLASS).all()
    print(f"wrote {len(plan)} training slides to {TRAIN_DIR.relative_to(ROOT)}:", stratum_counts(plan))
    report_balancing(df, train, plan)

    load_features(ann, det, use_cache=False)
    load_training_features(plan, use_cache=False)
    load_fold_features([fold_plan(df, k) for k in range(5)], patches, use_cache=False)
    print("features cached")


def report_balancing(df, train, plan):
    y = states_of(df.cls.values)[train]
    after = stratum_counts(plan)
    wells = []
    for r, reagent in enumerate(REAGENTS):
        for s, word in enumerate(("smooth", "clumped")):
            nm = f"{reagent} {word}"
            wells += [dict(stratum=nm, stage="Before", n=int((y[:, r] == s).sum())), dict(stratum=nm, stage="After", n=after[nm])]
    slides, pools = [], []
    for c in CLASSES:
        rows = plan[plan.cls == c]
        slides += [dict(group=DISPLAY[c], stage="Before", n=int((df.cls[train] == c).sum())), dict(group=DISPLAY[c], stage="After", n=len(rows))]
        pools.append(dict(group=DISPLAY[c], states=reagent_states(c), real=int((rows.kind == "real").sum()), composite=int((rows.kind == "composite").sum()),
                          **{f"source_groups_{k}": int(rows[f"group_{k}"].nunique()) for k in "abd"}))
    _common.save_json("dataset_analysis/balancing.json", dict(
        n_train=len(plan), per_class=TRAIN_PER_CLASS, n_wells=3 * len(plan), n_real_train_photos=len(train), wells=wells, slides=slides, composition=pools))


def report_dataset(df, ious):
    gaps = df["time"].diff().dt.total_seconds().dropna()
    found = ious.max(1) > 0
    tab = pd.crosstab(df["cls"], df["split"]).reindex(CLASSES).assign(images=df["cls"].value_counts())
    tab["slides"] = df.groupby("cls")["slide"].nunique()
    for s in ("train", "val", "test"):
        tab[f"{s}_slides"] = df[df.split == s].groupby("cls")["slide"].nunique()
    tab = tab.fillna(0).astype(int)
    print(tab)
    bneg = df[df.cls == "B_Negative"]
    order = df["cls"] != df["cls"].shift()
    _common.save_json("dataset_analysis/dataset.json", dict(
        n_images=len(df), n_slides=int(df.slide.nunique()), table=tab.reset_index(names="cls").to_dict("records"),
        longest_gap_within_slide_s=float(gaps[(df.slide.diff().iloc[1:] == 0).values].max()),
        shortest_gap_between_slides_s=float(gaps[(df.slide.diff().iloc[1:] != 0).values].min()),
        class_change_within_2min=int(((gaps <= 120).values & order.iloc[1:].values).sum()),
        photos_per_slide_max=int(df.slide.value_counts().max()),
        bneg=[dict(image=r.image, time=str(r.time), slide=int(r.slide)) for r in bneg.itertuples()],
        detector=dict(images=len(df), detected=int(found.sum()),
                      all_iou_over_50=int((ious.min(1) > 0.5).sum()), all_iou_over_75=int((ious.min(1) > 0.75).sum()),
                      mean_iou=dict(zip(REAGENTS, ious[found].mean(0).round(4).tolist())),
                      failures=df.image[ious.min(1) <= 0.5].tolist())))
    print("detected", found.mean(), "IoU>.5 all wells", (ious.min(1) > .5).mean(), df.image[ious.min(1) <= .5].tolist()[:30])


if __name__ == "__main__":  # needed on Windows: joblib starts new processes
    main()
