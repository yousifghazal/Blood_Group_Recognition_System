"""Build the three presentations from saved results.

Usage: python scripts/build_decks.py [template.pptx]
The template supplies the university cover and the slide design. By default the cover of the current M3 deck is used.
"""
import io
import json
import sys
from pathlib import Path

import _common  # noqa: F401
from deck_kit import INK, MUTED, TEAL, Deck

from src.config import DISPLAY, MODELS_DIR, REPORTS_DIR, ROOT
from src.results import all_models, load_json

M = all_models()
D, B = load_json("dataset_analysis/dataset.json"), load_json("dataset_analysis/balancing.json")
M2, AB = load_json("model_comparison/m2_reproduction.json"), load_json("model_comparison/bneg_ablation.json")
T, CL, ER = load_json("testing/test_summary.json"), load_json("model_comparison/clahe_ablation.json"), load_json("model_comparison/error_analysis.json")
EC = {n: r["cross_check"]["cv"] for n, r in M.items()}  # errors and warnings in cross-validation
best = json.loads((MODELS_DIR / "metadata.json").read_text())["default_model"]
b, det, n = M[best], D["detector"], D["n_images"]
P = lambda v, d=1: f"{100 * v:.{d}f}%"
DA, CM, TC, MC, SH = (REPORTS_DIR / "dataset_analysis", REPORTS_DIR / "confusion_matrices", REPORTS_DIR / "training_curves",
                      REPORTS_DIR / "model_comparison", ROOT / "presentations" / "screenshots")
right = lambda r: f"{round(r['accuracy'] * r['n_images'])} of {r['n_images']}"
CMP_HEAD = ["Model", "Type", "CV accuracy", "CV precision", "CV recall", "CV F1", "CV errors without warning", "Test end-to-end"]
CMP = [[k, r["kind"], P(r["cv"]["accuracy"]), P(r["cv"]["macro_precision"]), P(r["cv"]["macro_recall"]), P(r["cv"]["macro_f1"]), EC[k]["confident_errors"], P(r["test_end_to_end"]["accuracy"])] for k, r in M.items()]
best_row = list(M).index(best)
tests = f"{T['passed']} passed, {T['failed']} failed, {T['skipped']} skipped"
wells = {(w["stratum"], w["stage"]): w["n"] for w in B["wells"]}
rh_neg = next(c["source_groups_d"] for c in B["composition"] if c["group"] == "B-")
W = 12.0


hard = next(k for k in ER["known_cases"] if k["image"] == "B_Positive_010")["readings"].values()
hard_case = (f"B_Positive_010 is misread by {sum(not q['correct'] for q in hard)} of 6 models, "
             f"{sum(not q['correct'] and q['uncertain'] for q in hard)} of them with a warning: a false B- is possible.")


def compare(d, eyebrow, notes=""):
    d.slide(eyebrow, "Model Comparison: Classical ML and Deep Learning", notes, TEAL)
    d.table(CMP_HEAD, CMP, [1.6, .6, 1.2, 1.2, 1.1, .9, 1.6, 1.3], y=1.65, row_h=.5, strong=(2,), mark=(best_row,), center_from=1)
    d.text(.67, 5.45, W, 1.2, [f"CV: grouped 5-fold cross-validation on {n} photos. Test: {b['test']['n_images']} held-out photos with automatic well detection. Precision, recall and F1 are macro averages.",
                             f"The leading models differ by only a few photos, so no model is clearly better. {best} is the default, chosen by cross-validation."], gap=6)


def ablation(d, eyebrow, notes=""):
    d.slide(eyebrow, "Which Strategy Recognises an Unseen B- Slide?", notes)
    d.table(["Strategy", "Accuracy", "Macro F1", "B- photos correct"], [[a["strategy"], P(a["accuracy"]), P(a["macro_f1"]), f"{a['bneg_correct']} of 4"] for a in AB],
            [4.2, 1.2, 1.2, 1.6], y=1.65, row_h=.46, mark=(len(AB) - 1,), center_from=1)
    d.cards([("Finding", "Augmentation was not enough", "Copies of one slide are still one slide, so an unseen B- stayed at 0 of 4."),
             ("Finding", "Learning wells worked", "Smooth Anti-A, clumped Anti-B and smooth Anti-D are common in other groups."),
             ("Caution", "One slide is not a rate", "The result shows that the method can work. It does not measure B- accuracy.")], y=5.1, h=1.65)


def leakage(d, eyebrow, notes=""):
    d.slide(eyebrow, "The M2 Random Split Was Optimistic", notes)
    d.stats([(f"{M2['test_images_whose_slide_is_in_train']} / {M2['n_test']}", "M2 test photos sharing a capture group with training"),
             (P(M2["rows"][0]["random_split_accuracy"]), "SVM on RGB features, random split"), (P(M2["rows"][0]["grouped_cv_accuracy"]), "Same recipe, capture groups kept apart")])
    d.table(["Model", "Features", "Random split", "Grouped 5-fold", "B- correct"],
            [[r["model"], "RGB" if r["features"] == "rgb" else "RGB after CLAHE", P(r["random_split_accuracy"]), P(r["grouped_cv_accuracy"]), f"{r['grouped_cv_bneg']} of 4"] for r in M2["rows"]],
            [1.5, 1.8, 1.4, 1.4, 1.1], y=3.65, row_h=.46, center_from=2)
    d.text(.67, 6.2, W, .6, "M2 reported 98.23% (SVM) and 94.69% (KNN). KNN is reproduced exactly; the SVM setting behind 98.23% is not in the shared notebook.")


def architecture(d, eyebrow, notes=""):
    d.slide(eyebrow, "System Architecture Pipeline", notes)
    d.cards([("01 · Input", "Slide Photo", "JPG or PNG, checked, oriented and resized."), ("02 · Detect", "Three Wells", "Colour-based detection of Anti-A, Anti-B and Anti-D."),
             ("03 · Classify", "Clumped or Smooth", "One of six trained models reads each well."), ("04 · Decide", "ABO/Rh Group", "Rule table, confidence and uncertainty flag.")], y=1.75, h=2.0)
    d.panel("Classical path", ["77 colour, texture and clumping features", "SVM, KNN, random forest, XGBoost"], .67, 4.1, 5.83, 2.3)
    d.panel("Deep learning path", ["128 × 128 pixel crops, normalised", "Custom CNN and MobileNetV2"], 6.84, 4.1, 5.83, 2.3, TEAL)


def limits(d, eyebrow, notes=""):
    d.slide(eyebrow, "Limitations", notes)
    d.cards([("Data", "One B- slide", "B- accuracy cannot be estimated. Rh-negative slides are few overall."), ("Data", "One camera and tile", "Other phones, lighting and materials are untested."),
             ("Data", "Unknown donors", "Different slides of one donor may be in different splits."), ("System", "Fixed well order", "A wrong order is noticed only when the reagent colour is visible."),
             ("System", "No control well", "An invalid test cannot be recognised."), ("Use", "Not clinical", "Academic prototype. Never for medical decisions.")], y=1.75, h=2.15, cols=3)


def version_table(d, eyebrow):
    d.slide(eyebrow, "Version History", accent=TEAL)
    d.table(["Version", "Milestone", "What was delivered"], [["1.0", "M1 proposal", "Problem, scope, requirements, target above 90%"],
            ["2.0", "M2 baseline", "CLAHE, crops from label files, RGB features, SVM and KNN"],
            ["3.0", "M3 development", "Well detector, texture features, six models, grouped evaluation, B- strategy, tests"],
            ["4.0", "M4 final delivery", "Web application, final and documentation slides, notebook, defence guide"],
            ["5.0", "Balanced data", "8,000 training slides, 24 more features, reagent check, second opinion, all models retrained"],
            ["Planned", "After the course", "More B- slides, external validation, automatic well order, control well"]], [1, 1.7, 6], y=1.8, row_h=.56)
    d.text(.67, 5.9, W, .6, "Not done: ABO-BTI validation (data not supplied), EfficientNetB0 (optional), GAN or diffusion images (unsuitable for one slide).")


def testing(d, eyebrow):
    d.slide(eyebrow, "Testing and Validation Evidence", accent=TEAL)
    d.stats([(str(T["passed"]), "automated tests passed"), (str(T["failed"]), "tests failed"), ("13", "areas covered, from upload to web pages")])
    d.table(["Area", "What is checked"], [["Input", "Valid JPG and PNG; wrong, empty, oversized, corrupt and tiny files refused"], ["Wells", "Three ordered wells for all eight groups; blank and noise images refused"],
            ["Logic", "All eight groups, uncertainty flag, swapped reagents, second opinion"], ["Training set", "1,000 slides in each of 8 folders, training photos only, no group in two splits"], ["Models", "Six models load and predict; default model reads one held-out slide per group"],
            ["Web app", "Six pages, rule demo, sample slide, valid and invalid upload"]], [1.2, 6], y=3.5, row_h=.41)
    d.text(.67, 6.5, 11, .4, f"Run on {T['date']}, Python {T['python']}. Evidence: reports/testing/", color=MUTED)


# ------------------------------------------------------------------ final presentation
def final(tpl):
    d = Deck(tpl)
    d.dark("Yarmouk University · DA 360 · Pattern Recognition", "Automated Blood Group Recognition System", "Milestones 3 and 4: Development, Final Delivery and Reflection")
    d.slide("Project overview", "From a Slide Photo to a Blood Group", "Introduce the task: three drops, two possible states each, eight possible groups.")
    d.picture(SH / "recognition.png", .67, 1.6, 6.4, 5.1, "Recognition page showing a held-out B- slide", True)
    d.panel("What the system does", [("**Input: ", "a phone photo of three blood drops"), ("**Reading: ", "clumped or smooth in each well"), ("**Output: ", "one of eight ABO/Rh groups with a confidence score"), ("**Models: ", "four classical and two deep learning"), ("**Status: ", "academic prototype, not a medical device")], 7.4, 1.6, 5.27, 5.1)
    d.slide("Problem statement", "Manual Reading Is Slow and Subjective")
    d.cards([("Challenge", "Human fatigue", "Technicians inspect many slides by eye. Fine clumping is easy to miss."), ("Approach", "Read the pattern", "Clumping is a visual texture, which makes it a pattern recognition task."), ("Target", "Above 90% accuracy", "Set in Milestone 1, across all eight groups.")], y=1.8, h=1.9)
    d.table(["Anti-A", "Anti-B", "Anti-D", "Blood group"], [["Clumped", "Smooth", "Clumped / Smooth", "A+ / A-"], ["Smooth", "Clumped", "Clumped / Smooth", "B+ / B-"], ["Clumped", "Clumped", "Clumped / Smooth", "AB+ / AB-"], ["Smooth", "Smooth", "Clumped / Smooth", "O+ / O-"]], [1, 1, 1.5, 1], y=4.1, row_h=.48, strong=(3,))
    d.slide("Where we came from", "Milestone 1 and Milestone 2 Recap")
    d.panel("M1 · Proposal", ["Problem, stakeholders and requirements", "Decision table for the eight groups", "Plan to compare SVM, KNN and CNN", "Target above 90% accuracy"], .67, 1.75, 5.83, 2.9)
    d.panel("M2 · Baseline prototype", ["CLAHE and cropping from label files", "RGB mean and deviation features", "SVM 98.23% and KNN 94.69%, as reported then", "B-: 0 of 1 test photos correct"], 6.84, 1.75, 5.83, 2.9, TEAL)
    d.cards([("Open", "Texture features", "Add GLCM measures."), ("Open", "CNN", "Train a deep learning model."), ("Open", "B- balance", "Only four photos.")], y=4.95, h=1.55)
    d.slide("Milestone 3", "Milestone 3 Objectives and Outcome")
    d.table(["Objective", "Outcome"], [["Process new photos", f"Well detector built: three wells found in {det['detected']} of {n} photos"], ["Add texture features", "77 features per well, including GLCM and LBP"], ["Compare ML and DL", "Six models under one evaluation protocol"],
            ["Balance the classes", "1,000 training slides per group, made from real wells"], ["Validate properly", "Capture groups never cross the split"], ["Test the software", tests]], [1.4, 4], y=1.8, row_h=.62)
    architecture(d, "Updated end-to-end workflow", "New since M2: automatic detection, per-well classification, uncertainty flag.")
    d.slide("Dataset analysis", f"{n} Photos, but Only {D['n_slides']} Capture Groups", "Photos taken within two minutes of the same class form one group. Groups are a cautious unit, not an exact slide count.", TEAL)
    d.picture(DA / "class_distribution.png", .67, 1.55, 8.2, 4.2, "Photos and capture groups per blood group", True)
    d.panel("Why it matters", ["Each slide was photographed several times", "Near-identical photos in training and test inflate accuracy", "We split by capture group"], 9.15, 1.55, 3.52, 4.2, TEAL)
    d.text(.67, 6.0, 11.4, .8, "Also found: in two photos of one B+ slide the Anti-B and Anti-D labels are swapped. The class label stays correct.")
    leakage(d, "Checking the baseline", "The M2 numbers were measured correctly, but on a split that was too easy.")
    d.slide("The hardest class", "B- Has Four Photos of One Slide", "Say this clearly: there is one independent B- example.")
    d.stats([("4", "B- files in the dataset"), ("2", "photos, five seconds apart, each cropped twice"), ("1", "independent B- slide")])
    d.panel("Consequence", ["B- can be used for training or for testing, never both", "We keep it for testing: the models have never seen a B- slide", "No balancing method can replace new B- slides from other donors"], .67, 3.7, W, 2.3)
    d.slide("Augmentation methodology", "New Slides Made from Real Wells", "Hue is unchanged because reagent colour is meaningful. No warping or blurring, since that may create or erase clumps. Every well shown is real.", TEAL)
    d.picture(DA / "bneg_augmentation.png", .67, 1.55, 7.6, 3.6, "Composed B- training slides with the source of each well", True)
    d.panel("Rules", ["Split by capture group first", "Join three real wells by the ABO/Rh rule", "Small rotation, shift, zoom, flips, light", "Hue is never changed"], 8.55, 1.55, 4.12, 3.6, TEAL)
    d.text(.67, 5.45, W, 1.1, [("**No real B- photo is used. ", "The only B- slide is in the test set. All 1,000 B- training slides join wells from other blood groups."), ("**No GAN or diffusion. ", "One slide cannot teach a generator how slides differ, and invented clumps could be wrong.")], gap=6)
    d.slide("Before and after", "1,000 Training Slides per Blood Group")
    d.picture(DA / "balancing_wells.png", .67, 1.55, 5.85, 3.4, "Real training wells and the balanced set", True)
    d.picture(DA / "balancing_slides.png", 6.82, 1.55, 5.85, 3.4, "Real training photos and the balanced set", True)
    d.text(.67, 5.2, 5.7, 1.2, [("**Wells. ", f"Smooth Anti-D rises from {wells['Anti-D smooth', 'Before']} to {wells['Anti-D smooth', 'After']:,}. They still come from only {rh_neg} capture groups.")])
    d.text(6.82, 5.2, 5.7, 1.2, [("**Slides. ", f"{B['n_train']:,} slides from {B['n_real_train_photos']} training photos. They are new combinations, not {B['n_train']:,} independent samples.")])
    ablation(d, "Minority class results")
    d.slide("Classical pattern recognition", "Classical ML Pipeline")
    d.cards([("18 features", "Colour", "Mean and deviation in RGB, HSV and LAB."), ("10 features", "GLCM", "Contrast, homogeneity, energy, correlation, entropy."), ("18 features", "LBP", "Local texture pattern histogram."), ("31 features", "Agglutination", "Clumps, edges, centre and rim inside the drop.")], y=1.75, h=1.9)
    d.table(["Model", "Selected settings", "Trained on"], [[k, ", ".join(f"{a} = {v}" for a, v in r["params"].items()), "8,000 balanced slides"] for k, r in M.items() if r["kind"] == "ML"], [1.4, 3, 2.4], y=4.05, row_h=.48)
    d.slide("Deep learning", "Deep Learning Pipeline", accent=TEAL)
    d.panel("Custom CNN", ["Four convolution blocks, 16 to 128 filters", f"{M['Custom CNN']['n_params']:,} parameters, trained from scratch"], .67, 1.6, 5.83, 1.75)
    d.panel("MobileNetV2", ["ImageNet weights, first 14 blocks frozen", f"{M['MobileNetV2']['n_params']:,} parameters, last blocks and head trained"], 6.84, 1.6, 5.83, 1.75, TEAL)
    d.picture(TC / "custom_cnn.png", .67, 3.6, 5.83, 2.3, "Custom CNN training curves", True)
    d.picture(TC / "mobilenetv2.png", 6.84, 3.6, 5.83, 2.3, "MobileNetV2 training curves", True)
    d.text(.67, 6.15, W, .6, "Trained on the 8,000 balanced slides with label smoothing, a learning-rate schedule, early stopping and checkpointing.")
    compare(d, "One protocol for all models")
    d.slide("Final evaluation", f"Final Metrics: {best}", "Always give the interval and the number of groups together with the percentage.")
    d.stats([(P(b["cv"]["accuracy"]), f"grouped cross-validation, {right(b['cv'])} photos"), (P(b["test_end_to_end"]["accuracy"], 0), f"held-out end-to-end test, {right(b['test_end_to_end'])} photos"), (P(b["cv"]["macro_f1"]), "macro F1 in cross-validation")], y=1.75, h=1.7)
    d.panel("How to read these numbers", [("**Interval: ", f"95% range for capture groups is {P(b['cv']['slide_ci95'][0])} to {P(b['cv']['slide_ci95'][1])}"), ("**Test set: ", f"only {b['test']['n_slides']} capture groups, one camera and one tile type"),
            ("**Disclosure: ", "a B- test photo led to a detector rule, and test photo B_Positive_010 was a known error"), ("**Expectation: ", "accuracy on other equipment will probably be lower")], .67, 3.8, W, 2.85)
    d.slide("Error analysis", "Confusion Matrix and Remaining Errors", accent=TEAL)
    slug = lambda k: k.lower().replace(" (rbf)", "").replace(" ", "_")
    d.picture(CM / f"{slug(best)}_cv.png", .67, 1.5, 5.4, 5.2, f"Confusion matrix of {best}", True)
    d.picture(MC / "error_examples.png", 6.35, 1.5, 6.32, 3.7, "Photos misread by at least one model", True)
    d.text(6.35, 5.4, 6.3, 1.3, ["Hard cases are very fine clumping and one large solid clump.", hard_case], gap=6)
    d.slide("Final product", "Web Application Overview")
    d.cards([("Page", "Home", "Overview and interactive ABO/Rh rule."), ("Page", "Recognition", "Upload, detected wells, group, confidence."), ("Page", "Performance", "ML and DL metrics, matrices, curves."), ("Page", "Dataset explorer", "Distribution, balancing, B- analysis."),
             ("Page", "Documentation", "Architecture, algorithms, limits."), ("Page", "About", "Course, team, scope, milestones.")], y=1.75, h=1.75, cols=3)
    d.text(.67, 5.85, W, .8, "Built with Streamlit and connected to the six saved models. Uncertain results and unsuitable photos are reported instead of guessed.")
    d.slide("Real screenshots", "The Application in Use", accent=TEAL)
    d.picture(SH / "home.png", .67, 1.55, 5.85, 3.95, "Home page", True)
    d.picture(SH / "performance.png", 6.82, 1.55, 5.85, 3.95, "Performance page", True)
    d.text(.67, 5.75, 5.7, .8, [("**Home. ", "Switch a well between smooth and clumped and the group changes.")])
    d.text(6.82, 5.75, 5.7, .8, [("**Performance. ", "Six models scored with the same protocol.")])
    testing(d, "Milestone 3 evidence")
    d.slide("Technical implementation", "Modular and Reproducible Code")
    d.table(["Part", "Content"], [["src/", "Preprocessing, detection, features, models, rule, inference"], ["scripts/", "Data preparation, training, evaluation, reports, slides"], ["models/", "Six trained models"], ["app/", "Six-page Streamlit application"],
            ["tests/", f"{T['passed']} automated tests"], ["notebooks/", "Self-contained Google Colab notebook"]], [1.2, 5], y=1.75, row_h=.5)
    d.text(.67, 5.6, W, .8, "Python, OpenCV, scikit-image, scikit-learn, XGBoost, PyTorch, Streamlit, pytest. PyTorch follows the M2 notebook; M1 had named TensorFlow.")
    version_table(d, "Project evolution")
    limits(d, "What we cannot claim")
    d.slide("Next steps", "Future Work", accent=TEAL)
    d.cards([("First", "More B- slides", "From many donors. Nothing else gives real evidence for B-."), ("Second", "External validation", "Other cameras and tiles, and ABO-BTI."), ("Third", "Recognise reagents", "Use colour, so well order no longer matters."), ("Fourth", "Control well", "Detect invalid tests.")], y=2.2, h=2.3)
    d.slide("Reflection", "What We Learned from the Results", "Each member adds a personal reflection in their own words.")
    d.panel("What worked", ["Checking the data before modelling", "Reading wells, then applying the rule", "Texture and clumping features"], .67, 1.75, 5.83, 2.5, TEAL)
    d.panel("What did not", ["Random image splits", "RGB averages alone", "Augmentation as a cure for one B- slide"], 6.84, 1.75, 5.83, 2.5)
    d.text(.67, 4.6, W, 1.6, [("**ML or DL? ", "Both reached similar accuracy. Classical models are smaller and easier to explain; networks need no hand-made features."), ("**Personal reflections: ", "to be completed by each team member in Reflection_Report.pptx.")], 14, gap=8)
    d.slide("Milestone 4", "Final Delivery", accent=TEAL)
    d.table(["M4 requirement", "Deliverable", "Status"], [["Final product", "Web application with six models", "Ready"], ["Presentation and demo", "This deck and a demo script", "Ready to present"], ["Individual oral defence", "Question and answer guide", "Each member defends"],
            ["Reflection report", "Project part written", "Team completes personal part"], ["Peer and self-evaluation", "Blank forms", "Team completes"]], [2, 3, 2.2], y=1.8, row_h=.6, strong=(2,))
    d.dark("Milestones 3 and 4", "A Working System with Honest Limits", f"{P(b['cv']['accuracy'])} in grouped cross-validation, above the 90% target. B- still needs more real slides.", True)
    d.save(ROOT / "presentations" / "M3_M4_Final_Presentation.pptx")


# ------------------------------------------------------------------ M3 documentation
def m3(tpl):
    d = Deck(tpl)
    d.dark("Yarmouk University · DA 360 · Milestone 3", "Milestone 3 Technical Documentation", "Development and Implementation")
    d.slide("M3 requirements", "What Milestone 3 Asks For and Where It Is")
    d.table(["Requirement", "Evidence", "Status"], [["Working solution", "src/, models/, app/, Colab notebook", "Complete"], ["Testing and validation", "tests/, Testing_Report.pptx, reports/", "Complete"], ["Technical documentation", "This deck and M3_DOCUMENTATION.md", "Complete"], ["Version history", "Version_History.pptx", "Complete"]], [1.8, 3.2, 1], y=1.9, row_h=.65, strong=(2,))
    architecture(d, "Detailed architecture")
    d.slide("Code structure", "Modules and Responsibilities", accent=TEAL)
    d.table(["Module", "Responsibility"], [["preprocessing", "Upload checks, decoding, resizing, CLAHE, label parsing"], ["roi_extraction", "Automatic well detection and cropping"], ["feature_extraction", "77 features per well, reagent colour check"], ["augmentation / synthesis", "Safe changes; 1,000 training slides per group"],
            ["dataset", "Capture groups, splits, crop cache"], ["ml_models / deep_learning", "Models, tuning, training"], ["classification_logic", "ABO/Rh rule and uncertainty"], ["evaluation / inference", "Shared metrics; end-to-end prediction"]], [1.6, 4], y=1.6, row_h=.52)
    d.slide("Dataset structure", "Photos, Capture Groups and Splits")
    d.table(["Group", "Photos", "Capture groups", "Train photos", "Validation photos", "Test photos"], [[DISPLAY[t["cls"]], t["images"], t["slides"], t["train"], t["val"], t["test"]] for t in D["table"]], [1, 1, 1.3, 1.2, 1.4, 1.1], y=1.6, row_h=.47, mark=(3,), center_from=1)
    d.text(.67, 6.05, 11.4, .8, "A capture group holds consecutive photos of one class taken within two minutes. It is a cautious unit: slides prepared together may share a group.")
    leakage(d, "Data leakage")
    d.slide("Preprocessing", "From Photo to Three Well Crops", accent=TEAL)
    d.picture(DA / "preprocessing.png", .67, 1.55, W, 3.3, "Slide, well crops and CLAHE versions", True)
    d.panel("Steps and CLAHE decision", ["Decode, apply orientation, limit width to 1600 px, crop wells to 128 × 128 px", f"CLAHE brought no gain with a plain SVM ({P(CL['raw']['accuracy'])} without, {P(CL['CLAHE']['accuracy'])} with it). The final models use unmodified crops"], .67, 5.1, W, 1.6, TEAL)
    d.slide("ROI extraction", "Automatic Well Detection")
    d.stats([(f"{det['detected']} / {n}", "photos with three wells found"), (P(det["all_iou_over_50"] / n), "all wells with IoU above 0.5"), (P(det["all_iou_over_75"] / n), "all wells with IoU above 0.75")])
    d.panel("Method", ["M2 read boxes from YOLO-format label files; no detector had been trained, so new photos could not be used", "Measure each pixel's LAB colour distance from the tile", "Keep pale reagent only where it touches strong colour, then close gaps", "Reject wrong sizes and shapes, and regions cut by two image edges such as fingers", "Measure each drop again against the tile next to it", ("**Disclosure: ", "the edge rule was added after a B- test photo failed")], .67, 3.65, W, 3.05)
    d.slide("Feature engineering", "77 Features per Well", accent=TEAL)
    d.table(["Group", "Count", "Measures", "Why"], [["Colour", "18", "Mean and deviation in RGB, HSV, LAB", "Reagent shows through when blood clumps"], ["GLCM", "10", "Contrast, homogeneity, energy, correlation, entropy", "Clumps change neighbouring grey levels"],
            ["LBP", "18", "Uniform local binary patterns", "Fine granular texture"], ["Agglutination", "7", "Edges, local deviation, separation, clump count and size", "Direct description of clumping"], ["Drop only", "24", "Blood share, reagent contrast, boundary, centre and rim texture", "Fine clumping and one large clump"]], [1.2, .7, 3.4, 3], y=1.85, row_h=.7)
    d.slide("Classical ML", "Classical Models and Tuning")
    d.table(["Model", "Selected settings", "CV accuracy", "CV F1"], [[k, ", ".join(f"{a} = {v}" for a, v in r["params"].items()), P(r["cv"]["accuracy"]), P(r["cv"]["macro_f1"])] for k, r in M.items() if r["kind"] == "ML"], [1.4, 3.4, 1.1, 1], y=1.8, row_h=.58, center_from=2)
    d.bullets(["Scaling is fitted on training data only, inside the pipeline", "Settings are chosen by validation log-loss, inside each cross-validation fold", "SVM and XGBoost are calibrated on whole capture groups (Platt)"], y=5.1, h=1.5)
    d.slide("CNN implementation", "Custom CNN", accent=TEAL)
    d.panel("Architecture", ["Four blocks: convolution, batch norm, ReLU, max pooling", "Filters 16, 32, 64, 128", "Global average pooling, dropout 0.3, one output", f"{M['Custom CNN']['n_params']:,} parameters"], .67, 1.6, 4.9, 3.9)
    d.picture(TC / "custom_cnn.png", 5.85, 1.6, 6.82, 3.9, "Custom CNN loss and accuracy curves", True)
    d.text(.67, 5.8, W, .8, f"Stopped after {len(M['Custom CNN']['history'])} epochs; the best validation checkpoint is kept. Grouped cross-validation accuracy {P(M['Custom CNN']['cv']['accuracy'])}.")
    d.slide("Transfer learning", "MobileNetV2")
    d.panel("Setup", ["ImageNet weights", "First 14 feature blocks frozen", "Last blocks and new head trained", f"{M['MobileNetV2']['n_params']:,} parameters in total"], .67, 1.6, 4.9, 3.9)
    d.picture(TC / "mobilenetv2.png", 5.85, 1.6, 6.82, 3.9, "MobileNetV2 loss and accuracy curves", True)
    d.text(.67, 5.8, W, .8, f"Trained for {len(M['MobileNetV2']['history'])} epochs. Grouped cross-validation accuracy {P(M['MobileNetV2']['cv']['accuracy'])}. EfficientNetB0 was optional and was not trained.")
    d.slide("Augmentation methodology", "Synthesis Without Changing the Diagnosis", accent=TEAL)
    d.picture(DA / "bneg_augmentation.png", .67, 1.5, 7.3, 3.4, "Composed B- training slides with the source of each well", True)
    d.table(["Transform", "Range"], [["Rotation", "± 20°"], ["Shift", "± 5%"], ["Zoom", "0.92 to 1.10"], ["Brightness, contrast", "± 10%"], ["Flips", "50% each"], ["Hue, blur, warp", "Never"]], [1.6, 1.3], y=1.5, row_h=.48, x=8.25, w=4.42)
    d.text(.67, 5.2, W, 1.4, [("**Excluded: ", "hue change, shear, warping, blurring, GAN and diffusion, because they could alter reagent colour or create and erase clumps."), ("**Order: ", "split by capture group first. Validation and test photos are never changed.")], gap=6)
    d.slide("Class balancing", "1,000 Slides per Group, 4,000 Wells per Type")
    d.picture(DA / "balancing_wells.png", .67, 1.55, 5.85, 3.4, "Real training wells and the balanced set", True)
    d.picture(DA / "balancing_slides.png", 6.82, 1.55, 5.85, 3.4, "Real training photos and the balanced set", True)
    d.text(.67, 5.2, 5.7, 1.4, [("**Wells: ", f"all six reagent-by-state types are equal. Smooth Anti-D still comes from only {rh_neg} capture groups.")])
    d.text(6.82, 5.2, 5.7, 1.4, [("**Slides: ", "real training photos first, then new combinations of wells from three different capture groups. Training only.")])
    ablation(d, "B- strategy")
    d.slide("Training pipeline", "How the Networks Are Trained", accent=TEAL)
    d.cards([("Step 1", "Balanced set", "8,000 slides, 24,000 wells in every epoch."), ("Step 2", "Label smoothing", "Keeps the network from being too sure."), ("Step 3", "AdamW, schedule", "Learning rate falls when validation loss stalls."), ("Step 4", "Early stopping", "Best validation checkpoint is restored.")], y=1.8, h=2.0)
    d.panel("Reproduce", ["python scripts/prepare_data.py", "python scripts/train_ml.py", "python scripts/train_dl.py MobileNetV2 and \"Custom CNN\", each again with --cv", "python scripts/evaluate_end_to_end.py, then make_reports.py"], .67, 4.15, W, 2.4, TEAL)
    d.slide("Evaluation methodology", "One Protocol for Every Model")
    d.cards([("Tuning", "Validation set", "Settings and early stopping."), ("Comparison", "Grouped 5-fold", f"All {n} photos predicted by models that never saw their group."), ("Final check", "Held-out test", f"{b['test']['n_images']} photos, automatic well detection.")], y=1.8, h=2.0)
    d.bullets([("**Macro averages ", "count every group equally, so rare groups stay visible"), ("**Group accuracy ", "counts a capture group only if every photo is right"), ("**Wilson intervals ", "show the uncertainty of small samples"), ("**Model choice ", "uses cross-validation, never the test set")], y=4.3, h=2.2)
    compare(d, "Results")
    d.slide("Results", "Confusion Matrices in Cross-Validation", accent=TEAL)
    for i, f in enumerate(("svm", "custom_cnn", "mobilenetv2")):
        d.picture(CM / f"{f}_cv.png", .67 + i * 4.1, 1.6, 3.8, 3.7, f"Confusion matrix {f}", True)
    d.text(.67, 5.6, W, .9, "All six matrices and the classification reports are in reports/confusion_matrices/. The B- row holds four photos of one slide.")
    d.slide("Error analysis", "Photos the Models Misread")
    d.picture(MC / "error_examples.png", .67, 1.5, 7.2, 4.3, "Misread photos", True)
    d.panel("Findings", ["Very fine clumping looks smooth (B_Positive_010)", "One large clump: three photos of one slide (A_Positive_001 to 003) are misread by MobileNetV2 only, each with a warning", "Unusual reagent colours (B_Positive_066, swapped labels)", hard_case], 8.15, 1.5, 4.52, 4.3)
    d.text(.67, 6.05, 11.4, .7, f"{len(ER['cv_errors'])} different photos were misread by at least one of the six models in cross-validation.")
    testing(d, "Testing evidence")
    version_table(d, "Version history")
    limits(d, "Limitations")
    d.dark("Milestone 3 complete", "A Tested Solution, Measured Without Leakage", "Next: final product, presentation, oral defence and reflection in Milestone 4.", True)
    d.save(ROOT / "presentations" / "M3_Documentation.pptx")


# ------------------------------------------------------------------ M4 documentation
def m4(tpl):
    d = Deck(tpl)
    d.dark("Yarmouk University · DA 360 · Milestone 4", "Milestone 4 Final Delivery Documentation", "Product, Presentation, Oral Defence and Reflection")
    d.slide("M4 requirements", "What Milestone 4 Asks For and Where It Is")
    d.table(["Requirement", "Evidence", "Status"], [["Final product", "app/, src/, models/", "Ready"], ["Presentation and demo", "M3_M4_Final_Presentation.pptx, demo script", "Ready to present"], ["Individual oral defence", "Oral_Defence_Guide.pptx", "Each member defends"], ["Reflection report", "Reflection_Report.pptx", "Team completes personal part"],
            ["Peer and self-evaluation", "Peer_Self_Evaluation.pptx", "Team completes"]], [1.9, 3, 2], y=1.8, row_h=.62, strong=(2,))
    d.slide("Final product", "Results at Delivery", accent=TEAL)
    d.stats([(P(b["cv"]["accuracy"]), f"{best}, grouped cross-validation"), (P(b["test_end_to_end"]["accuracy"], 0), f"end-to-end test, {right(b['test_end_to_end'])} photos"), ("90%", "target set in Milestone 1")], h=1.7)
    d.panel("Read with care", [f"The test set has {b['test']['n_slides']} capture groups from one camera and one tile type", "B- is one slide, so its result is a demonstration and not a rate", "Accuracy on other equipment will probably be lower"], .67, 3.8, W, 2.3)
    d.slide("Web application architecture", "How the Application Is Connected")
    d.cards([("Browser", "Streamlit pages", "Six pages, one shared style."), ("Pipeline", "inference.py", "Checks, detection, prediction, rule."), ("Models", "models/", "Six saved models, loaded when needed."), ("Evidence", "reports/", "Charts and tables read saved results.")], y=1.8, h=1.9)
    d.bullets(["No prediction or metric in the interface is typed in by hand", "Errors are explained: wrong file type, unreadable image, missing wells", "Low confidence, a wrong reagent colour or a disagreeing second model marks the result as uncertain", "The disclaimer is visible on the recognition page"], y=4.2, h=2.3)
    for f, eyebrow, title, items in (("home", "Page guide", "Home: Learn the Rule", ["Switch each well between smooth and clumped", "The blood group changes at once", "Real wells from the dataset", "Key figures and links"]),
                                     ("recognition", "Page guide", "Recognition: Read a Photo", ["Upload a JPG or PNG, or pick a test slide", "Check the three boxes", "Read the group and each well", "Compare all six models"]),
                                     ("performance", "Page guide", "Performance: Compare the Models", ["Accuracy, precision, recall, F1", "Confusion matrix and report per model", "Training curves for networks", "M2 baseline checked again"]),
                                     ("dataset", "Page guide", "Dataset: Understand the Data", ["Photos and capture groups", "The 8,000 balanced training slides", "B- analysis and ablation", "Example photos"])):
        d.slide(eyebrow, title, accent=TEAL)
        d.picture(SH / f"{f}.png", .67, 1.5, 8.0, 5.2, f"Screenshot of the {f} page", True)
        d.panel("On this page", items, 8.95, 1.5, 3.72, 5.2, TEAL)
    d.slide("Installation and execution", "Run It on Any Laptop")
    d.table(["Step", "Command"], [["1. Create environment", "python -m venv .venv"], ["2. Activate (Windows)", ".venv\\Scripts\\activate"], ["3. Install", "pip install -r requirements.txt"], ["4. Start", "streamlit run app/app.py"], ["5. Test", "python -m pytest"]], [1.5, 3.5], y=1.8, row_h=.58)
    d.text(.67, 5.6, W, .9, "Python 3.10 or newer. The dataset is needed only for training. The Colab notebook contains all source code and uses the same Drive folder as M2.")
    d.slide("Troubleshooting", "Messages and What to Do", accent=TEAL)
    d.table(["Message", "Action"], [["Unsupported file type", "Export the photo as JPG or PNG"], ["Could not be decoded", "Choose another copy of the photo"], ["Fewer than three wells found", "Photograph from above, all drops visible and away from the edges"], ["Uncertain result", "Read the reason shown, then retake the photo or repeat the test"]], [1.8, 4], y=1.8, row_h=.65)
    d.slide("Demo", "Five-Minute Demo Plan")
    d.table(["Time", "Show", "Message"], [["0:00", "Home, change Anti-B", "This is the rule the system applies"], ["0:45", "Recognition, B- test slide", "The models never saw a B- slide"], ["1:45", "Upload an O+ photo", "Wells are found automatically"], ["3:00", "Upload an unsuitable photo", "The system refuses instead of guessing"], ["3:30", "Performance page", "Capture groups never cross the split"], ["4:15", "Dataset page, ablation", "Augmentation alone did not solve B-"]], [.8, 2.4, 3.4], y=1.7, row_h=.58)
    d.slide("Individual oral defence", "Topics Every Member Should Explain", "Names are assigned by the team.", TEAL)
    d.cards([("Data", "Leakage", "Why groups, not photos, are split."), ("Features", "GLCM", "What contrast and homogeneity measure."), ("Models", "SVM, KNN, CNN", "How each decides, and why MobileNetV2 is frozen."), ("Imbalance", "B-", "Why augmentation failed and wells worked."), ("Metrics", "Precision, recall, F1", "Why macro averages are used."), ("Limits", "Honest claims", "What one B- slide can and cannot show.")], y=1.75, h=1.95, cols=3)
    d.text(.67, 6.2, 11.4, .5, "Questions and model answers: Oral_Defence_Guide.pptx")
    d.slide("Reflection", "Project Reflection")
    d.panel("Achieved", ["Complete path from photo to blood group", "Target of 90% exceeded on this dataset", "Leakage in the baseline found and fixed"], .67, 1.75, 5.83, 2.3, TEAL)
    d.panel("Difficult", ["One independent B- slide", "Pale reagent, fingers and shadows in detection", "Models too close to rank with confidence"], 6.84, 1.75, 5.83, 2.3)
    d.panel("Personal reflections", ["To be written by each member in Reflection_Report.pptx"], .67, 4.4, W, 1.4)
    d.slide("Peer and self-evaluation", "Evaluation Criteria for the Team", accent=TEAL)
    d.table(["Form", "Criteria", "Completed by"], [["Self-evaluation", "Quality, deadlines, communication, understanding, problem solving", "Each member"], ["Peer evaluation", "Quality, reliability, communication, teamwork", "Each member, for the others"]], [1.4, 4, 1.8], y=2.0, row_h=.75)
    d.text(.67, 4.7, W, .8, "The forms in Peer_Self_Evaluation.pptx are blank on purpose. No score or comment has been filled in for anyone.")
    limits(d, "Limitations")
    d.slide("Delivery checklist", "What to Hand In", accent=TEAL)
    d.table(["Item", "Location", "Status"], [["Application and models", "app/, src/, models/", "Ready"], ["Final presentation", "presentations/M3_M4_Final_Presentation.pptx", "Ready"], ["M3 and M4 documentation", "documentation/, presentations/", "Ready"], ["Notebook", "notebooks/Blood_Group_Recognition_M3_M4.ipynb", "Ready"], ["Reflection, peer and self-evaluation", "Reflection_Report.pptx, Peer_Self_Evaluation.pptx", "Team completes"]], [2.2, 3.6, 1.3], y=1.8, row_h=.62, strong=(2,))
    d.dark("Milestone 4", "Ready to Present and Defend", "Before submission: complete the personal reflections and the evaluation forms.", True)
    d.save(ROOT / "presentations" / "M4_Documentation.pptx")


if __name__ == "__main__":
    # Read the template once: the default is one of the files that is written below.
    template = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "presentations" / "M3_Documentation.pptx").read_bytes()
    for build in (final, m3, m4):
        build(io.BytesIO(template))
