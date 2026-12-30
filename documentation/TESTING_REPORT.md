# Testing report

Run on 2026-12-28 with Python 3.12.10 on Windows-11-10.0.26300-SP0 by `python scripts/run_tests.py`.
**Result: 84 passed, 0 failed, 0 skipped.** Raw evidence: `reports/testing/*.xml` and `test_summary.json`. The "Actual" column comes from this run and is not written by hand.

## 1. Unit and integration tests

| ID | Area | Expected | Actual | Status |
|---|---|---|---|---|
| T-01 | Upload validation | JPEG and PNG accepted | 3 of 3 cases | Passed |
| T-02 | Invalid images | Wrong type, empty, oversized, corrupt and tiny files rejected with a clear message | 5 of 5 cases | Passed |
| T-03 | Preprocessing | Correct size and type; labels parsed; malformed lines ignored | 2 of 2 cases | Passed |
| T-04 | ROI extraction | Three ordered wells on a slide of every group; blank and noise images refused; pale halo included; finger ignored | 11 of 11 cases | Passed |
| T-05 | Feature extraction | 77 finite, repeatable values; fine clumping and a single large clump differ from a smooth drop | 3 of 3 cases | Passed |
| T-06 | Decision logic | All eight groups correct; uncertainty flag with reasons; swapped reagents and a disagreeing second model give a warning | 12 of 12 cases | Passed |
| T-07 | Augmentation and synthesis | Safe limits, unchanged hue and sharpness; equal strata; every composed slide follows the rule of its group; reproducible | 7 of 7 cases | Passed |
| T-08 | Leakage | No capture group in two splits or folds; training slides use training photos only; validation and test photos are originals | 5 of 5 cases | Passed |
| T-09 | Model loading | Six models load; unknown name refused; CNN reloads identically | 3 of 3 cases | Passed |
| T-10 | ML and DL inference | Valid probabilities and group from every model | 6 of 6 cases | Passed |
| T-11 | End-to-end | Default model reads one held-out slide per group; second opinion only warns; below 3 s | 12 of 12 cases | Passed |
| T-12 | Web application | Six pages run; demo, sample, valid and invalid upload work; training-set counts and metrics match the saved files | 11 of 11 cases | Passed |
| T-13 | Training set | 1,000 readable slides in each of 8 folders; 4,000 wells per type; every model trained on them | 4 of 4 cases | Passed |

## 2. Validation of the models

Grouped 5-fold cross-validation and a held-out test set; see `M3_DOCUMENTATION.md`, section 8.

| Model | Type | CV accuracy | CV precision | CV recall | CV F1 | Test accuracy, end-to-end | Test F1 |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | ML | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 100.0 % | 100.0 % |
| KNN | ML | 99.6 % | 97.0 % | 99.8 % | 98.3 % | 99.1 % | 98.4 % |
| Random Forest | ML | 99.6 % | 95.8 % | 99.8 % | 97.4 % | 99.1 % | 98.4 % |
| XGBoost | ML | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 99.1 % | 98.4 % |
| Custom CNN | DL | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 99.1 % | 98.4 % |
| MobileNetV2 | DL | 99.5 % | 99.3 % | 99.7 % | 99.5 % | 100.0 % | 100.0 % |

- Confusion matrices: `reports/confusion_matrices/*.png`
- Classification reports: `reports/confusion_matrices/classification_reports.md`
- Training curves: `reports/training_curves/`

## 3. Well detection

| Measure | Result |
|---|---|
| Photos with three wells found | 565 of 565 |
| All three wells with IoU above 0.5 | 565 of 565 (100.0 %) |
| All three wells with IoU above 0.75 | 559 of 565 (98.9 %) |

## 4. B- evaluation

Photos of the held-out B- slide read correctly, out of 4. All four show one slide, so this is a demonstration and not a success rate.

| Model | Cross-validation | Held-out test, end-to-end |
|---|---|---|
| SVM (RBF) | 4 | 4 |
| KNN | 4 | 4 |
| Random Forest | 4 | 4 |
| XGBoost | 4 | 4 |
| Custom CNN | 4 | 4 |
| MobileNetV2 | 4 | 4 |

All six models read the held-out B- slide correctly in all four photos. They were trained without any real B- photo.

## 5. Error analysis

Photos misread in cross-validation, with the models that misread them:

| Photo | Misread by |
|---|---|
| `B_Positive_010` | SVM (RBF) (warned), KNN, Random Forest, XGBoost, Custom CNN (warned) |
| `A_Positive_033` | KNN (warned) |
| `B_Positive_066` | Random Forest (warned) |
| `A_Positive_001` | MobileNetV2 (warned) |
| `A_Positive_002` | MobileNetV2 (warned) |
| `A_Positive_003` | MobileNetV2 (warned) |

Misread in the end-to-end test:

| Model | Photo and prediction |
|---|---|
| SVM (RBF) | None |
| KNN | `B_Positive_010` as B- |
| Random Forest | `B_Positive_010` as B- |
| XGBoost | `B_Positive_010` as B- |
| Custom CNN | `B_Positive_010` as B- |
| MobileNetV2 | None |

The most frequent failure is `B_Positive_010`, whose Anti-D drop is clumped very finely and looks smooth. Five of six models read it as B- in cross-validation. The default model and the custom CNN show a warning; KNN, random forest and XGBoost do not, so with those three a confident false B- is still possible.

MobileNetV2 now misreads three photos in cross-validation instead of one in the previous version. They are `A_Positive_001`, `A_Positive_002` and `A_Positive_003`: one slide with a single large clump, photographed within nine seconds. All three carry a warning. The settings were not tuned to repair this, because that would mean tuning on the photos used for scoring.

Uncertainty warning in cross-validation:

| Model | Photos misread in CV | Misread with warning | Misread without warning | Photos with warning |
|---|---|---|---|---|
| SVM (RBF) | 1 of 565 | 1 | 0 | 8 |
| KNN | 2 of 565 | 1 | 1 | 6 |
| Random Forest | 2 of 565 | 1 | 1 | 13 |
| XGBoost | 1 of 565 | 0 | 1 | 5 |
| Custom CNN | 1 of 565 | 1 | 0 | 8 |
| MobileNetV2 | 3 of 565 | 3 | 0 | 6 |

## 6. Not tested

- Photos from other cameras, tiles or laboratories
- Many simultaneous users
- Clinical accuracy
- The notebook on a live Colab session (it was executed locally)
