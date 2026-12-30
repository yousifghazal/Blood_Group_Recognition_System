"""Unit and integration tests. IDs (T-xx) match documentation/TESTING_REPORT.md."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from conftest import SAMPLES

from src import deep_learning as dl
from src.augmentation import NO_CHANGE, adjust_light, augment_crop, balance_well_indices, recombine_slides, sample_params
from src.classification_logic import decide, second_opinion, states_to_group
from src.config import CACHE_DIR, CLASSES, TRAIN_DIR, TRAIN_PER_CLASS, find_dataset, reagent_states
from src.feature_extraction import FEATURE_NAMES, check_reagents, extract_features
from src.inference import available_models, checker_for, default_model, load_model, predict_slide
from src.preprocessing import (ImageValidationError, clahe_normalize, decode_image, load_image, read_yolo_boxes,
                               resize_to_width, validate_upload)
from src.roi_extraction import WellDetectionError, crop_well, detect_wells
from src.synthesis import (MARGIN, PATCH, PARAM_NAMES, WELL, WELL_KEYS, plan_labels, plan_training_set, render_crop, render_slide,
                           render_well, split_slide, stratum_counts)

JPEG = (SAMPLES / "A_Positive.jpg").read_bytes()
MODELS = ["SVM (RBF)", "KNN", "Random Forest", "XGBoost", "Custom CNN", "MobileNetV2"]


# T-01 image upload validation
@pytest.mark.parametrize("name", ["a.jpg", "a.JPEG"])
def test_upload_accepts_jpeg(name):
    validate_upload(name, JPEG)


def test_upload_accepts_png(slide):
    ok, png = cv2.imencode(".png", slide)
    validate_upload("a.png", png.tobytes())
    assert decode_image(png.tobytes()).shape == slide.shape


# T-02 invalid image handling
@pytest.mark.parametrize("name,data,msg", [
    ("a.gif", JPEG, "Unsupported"), ("a.jpg", b"", "empty"), ("a.jpg", b"hello world", "not a valid"),
    ("a.png", b"\xff\xd8\xff" + b"0" * (25 * 1024 * 1024), "larger")])
def test_upload_rejects(name, data, msg):
    with pytest.raises(ImageValidationError, match=msg):
        validate_upload(name, data)


def test_corrupt_and_tiny_images_rejected():
    with pytest.raises(ImageValidationError, match="decoded"):
        decode_image(JPEG[:200])
    tiny = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))[1].tobytes()
    with pytest.raises(ImageValidationError, match="too small"):
        decode_image(tiny)


# T-03 preprocessing
def test_resize_and_clahe(slide):
    small = resize_to_width(slide, 500)
    assert small.shape[1] == 500 and resize_to_width(small, 900) is small
    out = clahe_normalize(small)
    assert out.shape == small.shape and out.dtype == np.uint8


def test_yolo_label_parsing(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("1 0.5 0.5 0.2 0.4\n0 0.1 0.5 0.4 0.4\nbad\n")
    assert read_yolo_boxes(f, 100, 50) == {1: (40, 15, 60, 35), 0: (0, 15, 30, 35)}


# T-04 ROI extraction
@pytest.mark.parametrize("cls", CLASSES)
def test_wells_found_in_order(cls):
    img = load_image(SAMPLES / f"{cls}.jpg")
    boxes = detect_wells(img)
    assert len(boxes) == 3 and boxes == sorted(boxes)
    assert all(crop_well(img, b).shape == (128, 128, 3) for b in boxes)


def test_blank_and_noise_images_raise(rng):
    with pytest.raises(WellDetectionError):
        detect_wells(np.full((400, 900, 3), 230, np.uint8))
    with pytest.raises(WellDetectionError):
        detect_wells(rng.integers(0, 255, (400, 900, 3), dtype=np.uint8))


def drawn_slide(halo=(226, 236, 240), size=60):
    """Tile with a pale blue, a yellow and a red drop, each with a small dark clump."""
    img = np.full((400, 1000, 3), (225, 224, 222), np.uint8)
    for x, colour in ((180, halo), (500, (235, 225, 130)), (820, (200, 40, 30))):
        cv2.circle(img, (x, 200), size, colour, -1)
        cv2.circle(img, (x, 200), size // 3, (120, 15, 20), -1)
    return img


def test_pale_reagent_halo_is_inside_the_box():
    x1, y1, x2, y2 = detect_wells(drawn_slide(halo=(190, 222, 226)))[0]
    assert x1 <= 125 and x2 >= 235 and y1 <= 145 and y2 >= 255  # the drop spans 120-240 by 140-260


def test_finger_at_the_corner_is_not_a_well():
    img = drawn_slide(halo=(150, 210, 220))
    clean = detect_wells(img)
    cv2.rectangle(img, (880, 330), (1000, 400), (215, 150, 125), -1)
    assert np.abs(np.array(detect_wells(img)) - np.array(clean)).max() <= 12


# T-05 feature extraction
def test_features_finite_named_and_repeatable(slide):
    crop = crop_well(slide, detect_wells(slide)[1])
    f = extract_features(crop)
    assert f.shape == (len(FEATURE_NAMES),) and np.isfinite(f).all()
    assert np.array_equal(f, extract_features(crop))
    assert np.isfinite(extract_features(np.zeros((128, 128, 3), np.uint8))).all()


def test_texture_separates_clumped_from_smooth(slide):
    a, b, _ = (extract_features(crop_well(slide, x)) for x in detect_wells(slide))  # B-: smooth, clumped, smooth
    k = FEATURE_NAMES.index("glcm_contrast_d2")
    assert b[k] > a[k]


def drop(rng, clumps):
    """A synthetic well: smooth, very fine clumps near the rim only, or one large clump."""
    img = np.full((128, 128, 3), (222, 221, 219), np.uint8)
    if clumps == "single":
        cv2.circle(img, (64, 64), 54, (150, 205, 215), -1)
        cv2.circle(img, (60, 66), 26, (110, 15, 25), -1)
        return img
    cv2.circle(img, (64, 64), 54, (190, 35, 30), -1)
    if clumps == "fine":
        for a, d in zip(rng.uniform(0, 2 * np.pi, 220), rng.uniform(36, 48, 220)):
            cv2.circle(img, (int(64 + d * np.cos(a)), int(64 + d * np.sin(a))), 1, (225, 150, 145), -1)
    return img


def test_fine_and_single_clumps_differ_from_a_smooth_drop(rng):
    f = {k: dict(zip(FEATURE_NAMES, extract_features(drop(rng, k)))) for k in ("smooth", "fine", "single")}
    assert f["fine"]["rim_fine_energy"] > f["smooth"]["rim_fine_energy"] + 0.5
    assert f["fine"]["boundary_length"] > f["smooth"]["boundary_length"]
    assert f["single"]["reagent_clump_distance"] > f["smooth"]["reagent_clump_distance"] + 40
    assert f["single"]["boundary_sharpness"] > f["smooth"]["boundary_sharpness"] + 5
    assert 0 < f["single"]["blood_fraction"] < 0.5


# T-06 blood group decision logic
@pytest.mark.parametrize("states,group", [
    ((1, 0, 1), "A_Positive"), ((1, 0, 0), "A_Negative"), ((0, 1, 1), "B_Positive"), ((0, 1, 0), "B_Negative"),
    ((1, 1, 1), "AB_Positive"), ((1, 1, 0), "AB_Negative"), ((0, 0, 1), "O_Positive"), ((0, 0, 0), "O_Negative")])
def test_all_eight_groups(states, group):
    assert states_to_group(*states) == group and reagent_states(group) == list(states)


def test_uncertainty_flag_and_bad_input():
    sure, unsure = decide([.01, .99, .02]), decide([.01, .60, .02])
    assert sure.group == unsure.group == "B_Negative"
    assert not sure.uncertain and unsure.uncertain
    assert sure.confidence == pytest.approx(.99 * .99 * .98)
    for bad in ([.1, .2], [.1, .2, 1.5]):
        with pytest.raises(ValueError):
            decide(bad)


def test_uncertainty_reasons_name_the_well():
    d = decide([.01, .60, .99])
    assert len(d.reasons) == 1 and "Anti-B" in d.reasons[0]
    d = decide([.01, .99, .99], warnings=["wrong order"])
    assert d.uncertain and d.reasons == ["wrong order"]


def test_second_opinion_only_warns_on_doubt():
    assert second_opinion([0, 1, 1], [.05, .97, .9], "SVM") == []
    differs, unsure = second_opinion([0, 1, .02], [.05, .97, .9], "SVM"), second_opinion([0, 1, .02], [.05, .97, .3], "SVM")
    assert differs == ["SVM reads Anti-D as clumped."] and "70% certain about Anti-D" in unsure[0]


def test_wrong_reagent_position_is_noticed():
    for c in CLASSES:
        img = load_image(SAMPLES / f"{c}.jpg")
        assert check_reagents([crop_well(img, b) for b in detect_wells(img)]) == [], c
    img = load_image(SAMPLES / "B_Negative.jpg")
    a, b, d = (crop_well(img, x) for x in detect_wells(img))
    assert "Anti-D position" in check_reagents([a, d, b])[0]


# T-07 augmentation and balancing
def test_augmentation_keeps_shape_and_hue(slide, rng):
    crop = crop_well(slide, detect_wells(slide)[1])  # clumps in yellow reagent
    hue = lambda im: np.deg2rad(cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[..., 0].astype(float) * 2)
    solid = (cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 1] > 90) & (crop.max(axis=2) < 225)
    for _ in range(20):
        aug = augment_crop(crop, rng)
        assert aug.shape == crop.shape and aug.dtype == np.uint8 and not np.array_equal(aug, crop)
        p = sample_params(rng)
        change = np.angle(np.exp(1j * (hue(adjust_light(crop, p.brightness, p.contrast)) - hue(crop))))[solid]
        assert np.rad2deg(np.abs(np.median(change))) < 3


def test_augmentation_stays_in_the_safe_range(rng):
    for p in (sample_params(rng) for _ in range(500)):
        assert abs(p.rotation) <= 20 and 0.92 <= p.zoom <= 1.10 and max(abs(p.shift_x), abs(p.shift_y)) <= 0.05
        assert 0.88 <= p.brightness <= 1.12 and 0.88 <= p.contrast <= 1.12


def test_rendering_keeps_fine_texture(rng):
    patch = cv2.GaussianBlur(rng.integers(0, 255, (PATCH, PATCH, 3), dtype=np.uint8), (0, 0), 1.5)
    sharp = lambda im: cv2.Laplacian(im, cv2.CV_64F).std()
    assert np.array_equal(render_well(patch, NO_CHANGE), patch[MARGIN:-MARGIN, MARGIN:-MARGIN])
    turned = render_well(patch, NO_CHANGE._replace(rotation=13.0))
    assert turned.shape == (WELL, WELL, 3) and sharp(turned) > 0.85 * sharp(render_well(patch, NO_CHANGE))


def fake_index():
    """Two capture groups per class with three photos each, but no B- photo at all."""
    rows = [dict(image=f"{c}_{g}{n}", cls=c, slide=2 * i + g) for i, c in enumerate(CLASSES) if c != "B_Negative" for g in (0, 1) for n in range(3)]
    return pd.DataFrame(rows)


def test_training_plan_is_balanced_and_follows_the_rule():
    df = fake_index()
    train = np.flatnonzero(df.image.str[-1] != "2")
    plan = plan_training_set(df, train, per_class=40, seed=1)
    assert plan.cls.value_counts().to_dict() == {c: 40 for c in CLASSES}
    assert set(stratum_counts(plan).values()) == {160}
    y, groups = plan_labels(plan)
    assert (y == np.array([reagent_states(c) for c in plan.cls])).all()
    for r, k in enumerate(WELL_KEYS):
        assert set(plan[f"src_{k}"]) <= set(train)
        source_state = [reagent_states(df.cls[i])[r] for i in plan[f"src_{k}"]]
        assert (np.array(source_state) == y[:, r]).all()
    mixed = plan.kind == "composite"
    assert all(len(set(g)) == 3 for g in groups[mixed]) and (plan.kind[plan.cls == "B_Negative"] == "composite").all()
    assert plan.equals(plan_training_set(df, train, per_class=40, seed=1))  # reproducible


def test_saved_and_in_memory_slides_are_identical(rng):
    patches = np.stack([[cv2.GaussianBlur(rng.integers(0, 255, (PATCH, PATCH, 3), dtype=np.uint8), (0, 0), 3) for _ in range(3)] for _ in range(42)])
    row = next(plan_training_set(fake_index(), np.arange(42), per_class=8).query("kind == 'composite'").itertuples())
    crops = split_slide(render_slide(patches, row))
    for r, k in enumerate(WELL_KEYS):
        params = NO_CHANGE._replace(**{n: getattr(row, f"{n}_{k}") for n in PARAM_NAMES})
        assert np.array_equal(crops[r], render_crop(patches[getattr(row, f"src_{k}"), r], params))


def test_well_balancing_equalises_strata(rng):
    y = np.array([reagent_states(c) for c in ["A_Positive"] * 20 + ["O_Negative"] * 5 + ["B_Positive"] * 9])
    extra = balance_well_indices(y, rng)
    counts = [int((y[:, r] == s).sum() + ((extra[:, 1] == r) & (y[extra[:, 0], r] == s)).sum()) for r in range(3) for s in (0, 1)]
    assert len(set(counts)) == 1


def test_recombination_builds_b_negative_without_b_negative(rng):
    cls = np.array(["A_Positive"] * 6 + ["B_Positive"] * 6 + ["O_Negative"] * 3)
    tri, names = recombine_slides(cls, 8, rng)
    y = np.array([reagent_states(c) for c in cls])
    assert (names == "B_Negative").sum() == 8
    for t, n in zip(tri, names):
        assert [y[t[r], r] for r in range(3)] == reagent_states(n)


# T-08 no data leakage between splits
@pytest.fixture(scope="module")
def index():
    f = CACHE_DIR / "index.csv"
    if not f.exists():
        pytest.skip("run scripts/prepare_data.py first")
    return pd.read_csv(f)


@pytest.fixture(scope="module")
def manifest():
    f = TRAIN_DIR / "manifest.csv"
    if not f.exists():
        pytest.skip("run scripts/prepare_data.py first")
    return pd.read_csv(f)


def test_capture_groups_never_cross_splits(index):
    df = index
    assert len(df) == 565
    assert (df.groupby("slide")["split"].nunique() == 1).all()
    assert (df.groupby("slide")["fold"].nunique() == 1).all()
    assert (df.groupby("slide")["cls"].nunique() == 1).all()
    assert set(df[df.cls == "B_Negative"].split) == {"test"}


def test_saved_photo_paths_survive_moving_the_project(index):
    assert not any(Path(p).is_absolute() for p in [*index.path, *index.label])


def test_training_slides_use_training_photos_only(index, manifest):
    held_out = index[index.split != "train"]
    for r, k in enumerate(WELL_KEYS):
        assert not set(manifest[f"image_{k}"]) & set(held_out.image) and not set(manifest[f"group_{k}"]) & set(held_out.slide)
        assert (index.image.to_numpy()[manifest[f"src_{k}"]] == manifest[f"image_{k}"]).all()
        state = np.array([reagent_states(c)[r] for c in index.cls])[manifest[f"src_{k}"]]
        assert (state == np.array([reagent_states(c)[r] for c in manifest.cls])).all()


def test_fold_training_sets_exclude_their_test_and_validation_folds(index):
    from src.synthesis import fold_plan
    for k in range(5):
        plan = fold_plan(index, k, per_class=130)
        used = np.unique(plan[["src_a", "src_b", "src_d"]])
        assert not set(index.fold[used]) & {k, (k + 1) % 5}


def test_validation_and_test_photos_are_original(index):
    images, _ = find_dataset()
    held_out = index[index.split != "train"]
    assert len(held_out) == 216 and all((images / c / f"{i}.jpg").exists() for c, i in zip(held_out.cls, held_out.image))


# T-13 the saved training set: 1,000 slides per blood group
def test_training_folder_has_1000_slides_per_class(manifest):
    assert TRAIN_PER_CLASS == 1000 and len(manifest) == 8000 and manifest.file.is_unique
    for c in CLASSES:
        assert len(list((TRAIN_DIR / c).glob("*.jpg"))) == 1000, c
    assert set(stratum_counts(manifest).values()) == {4000}


def test_training_slides_can_be_read(manifest):
    for f in manifest.groupby("cls").file.last():
        assert split_slide((TRAIN_DIR / f).read_bytes()).shape == (3, 128, 128, 3)


def test_generated_slides_are_never_taken_for_the_dataset(tmp_path, monkeypatch):
    for c in CLASSES:
        (tmp_path / TRAIN_DIR.name / c).mkdir(parents=True)
        (tmp_path / TRAIN_DIR.name / c / f"{c}_0001.jpg").write_bytes(b"x")
    monkeypatch.setenv("BGRS_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        find_dataset()


def test_every_model_was_trained_on_the_balanced_set():
    from src.results import all_models
    runs = all_models()
    assert set(runs) == set(MODELS)
    assert {r["n_train_slides"] for r in runs.values()} == {8000} and all("cv" in r for r in runs.values())


# T-09 model loading
def test_all_models_available():
    assert set(available_models()) == set(MODELS)


def test_unknown_model_rejected():
    with pytest.raises(KeyError):
        load_model("nope")


# T-10 / T-11 ML and DL inference, end to end on one held-out slide per group
@pytest.mark.parametrize("model", MODELS)
def test_inference_output_is_valid(model, slide):
    r = predict_slide(slide, model)
    assert len(r.p_clumped) == 3 and all(0 <= p <= 1 for p in r.p_clumped)
    assert r.decision.group in CLASSES and r.crops.shape == (3, 128, 128, 3)


@pytest.mark.parametrize("cls", CLASSES)
def test_default_model_reads_held_out_slide(cls):
    assert predict_slide(load_image(SAMPLES / f"{cls}.jpg")).decision.group == cls


def test_every_model_has_a_checker_of_the_other_family():
    dl_names = {"Custom CNN", "MobileNetV2"}
    for m in MODELS:
        assert (checker_for(m) in dl_names) != (m in dl_names)


def test_cross_check_never_changes_the_group(slide):
    a, b = predict_slide(slide, cross_check=True), predict_slide(slide, cross_check=False)
    assert a.decision.group == b.decision.group and a.p_clumped == b.p_clumped


def test_no_misread_photo_reaches_the_user_without_warning_by_the_default_model():
    from src.results import all_models
    u = all_models()[default_model()]["cross_check"]
    assert u["cv"]["confident_errors"] == u["test_end_to_end"]["confident_errors"] == 0


def test_requirement_under_three_seconds(slide):
    predict_slide(slide)  # warm-up: model load
    assert predict_slide(slide).seconds < 3


def test_saved_cnn_reloads_identically(slide, tmp_path):
    m = load_model("Custom CNN")
    dl.save_model(m, tmp_path / "m.pt")
    crops = np.stack([crop_well(slide, b) for b in detect_wells(slide)])[None]
    assert np.allclose(dl.predict_crops(m, crops), dl.predict_crops(dl.load_model("Custom CNN", tmp_path / "m.pt"), crops))
