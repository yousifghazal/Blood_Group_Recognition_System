# Milestone 3 documentation: Development and implementation

**Automated Blood Group Recognition System**, DA 360 Pattern Recognition, Yarmouk University.
Due week 12. Required evidence: working solution, testing and validation, technical documentation, version history.

> Academic prototype. Not a certified medical device. Never use its output for transfusion or any other medical decision.

## 1. Problem and M3 objectives

Manual reading of blood typing slides is slow and subjective. The system reads a photo of three drops (Anti-A, Anti-B, Anti-D), decides whether each drop is clumped or smooth, and derives one of eight ABO/Rh groups.

M2 ended with three open tasks: add GLCM texture features, train a CNN, and balance B-. M3 completes them and also fixes two problems found on the way: new uploads had no well detector, and the M2 data split leaked near-identical photos.

## 2. System architecture

```
photo -> validate, orient, resize -> detect 3 wells -> crop 128 x 128
      -> features -> SVM / KNN / Random Forest / XGBoost  \
      -> pixels   -> Custom CNN / MobileNetV2             /-> clumped or smooth per well
      -> ABO/Rh rule -> group + confidence + uncertainty flag
```

| Module | Responsibility |
|---|---|
| `src/preprocessing.py` | Upload checks, decoding, resizing, CLAHE, YOLO label parsing |
| `src/roi_extraction.py` | Automatic well detection and cropping |
| `src/feature_extraction.py` | 77 colour, texture and clumping features; reagent colour check |
| `src/augmentation.py` | Safe augmentation limits |
| `src/synthesis.py` | The 8,000 balanced training slides made from real wells |
| `src/dataset.py` | Capture groups, splits, crop cache |
| `src/ml_models.py`, `src/deep_learning.py` | Models, tuning, training |
| `src/classification_logic.py` | ABO/Rh rule and uncertainty |
| `src/evaluation.py`, `src/inference.py` | Shared metrics; end-to-end prediction |

## 3. Dataset audit

| Group | Photos | Capture groups | Training photos | Validation photos | Test photos |
|---|---|---|---|---|---|
| A+ | 122 | 39 | 73 | 27 | 22 |
| A- | 25 | 2 | 17 | 0 | 8 |
| B+ | 148 | 53 | 89 | 30 | 29 |
| B- | 4 | 1 | 0 | 0 | 4 |
| AB+ | 53 | 14 | 31 | 12 | 10 |
| AB- | 22 | 4 | 11 | 5 | 6 |
| O+ | 163 | 60 | 106 | 29 | 28 |
| O- | 28 | 7 | 22 | 2 | 4 |

- All 565 photos have exactly one box for each reagent. No byte-identical files exist.
- **Repeated photos.** EXIF times show that each slide was photographed several times. Consecutive photos of one class taken within two minutes form a *capture group*; the longest gap inside a group is 86 s. The 565 photos form **180 capture groups**.
- **Groups are a cautious unit, not an exact slide count.** Slides were photographed in batches, so slides of the same class prepared together (seen in one A- group) share a group. This can only make the split stricter. Groups with different labels are sometimes seconds apart; five such pairs were checked by eye and show different slides.
- **B- is one slide.** Its four files come from two photos taken five seconds apart, each cropped twice.
- **One label inconsistency.** In `B_Positive_065` and `B_Positive_066` the yellow Anti-B drop is labelled Anti-D and the clear drop Anti-B. Both are clumped, so the class label B+ is still correct. The files were left unchanged, but the two wells enter the training pool under their true reagent.
- **ABO-BTI** (432 images), named in M1 and M2, was not part of the supplied files and was not used.

### Data split without leakage

Whole capture groups go to training (about 60 %), validation (20 %) or test (20 %). The B- group is held out for testing, because it can only be in one split and this is the only way to test B- on an unseen slide. Tuning uses validation data. Grouped 5-fold cross-validation repeats the process over all photos.

## 4. Preprocessing and well detection

M2 cropped wells from the dataset's YOLO-format **label files**. No YOLO detector had been trained, so a new photo could not be processed. M3 adds one that works by colour:

1. Resize to 640 px and convert to LAB.
2. Measure each pixel's colour distance from the tile.
3. Keep pale reagent only where it touches strong colour (hysteresis), then close gaps.
4. Reject regions with the wrong size or shape, or cut by two image edges (fingers, bench objects).
5. Order the three largest regions from left to right.
6. Measure each drop again against the tile right around it. This recovers pale reagent and drops stray specks.

All 565 photos give three wells; 565 of 565 (100.0 %) have IoU above 0.5 with the annotations for every well, and 559 of 565 (98.9 %) above 0.75. Before step 6 was added these were 560 and 489. Settings were tuned on training and validation photos. **Disclosure:** the image-edge rule was added after a B- test photo failed, so end-to-end test results are not fully blind for the detector.

CLAHE is implemented as in M2. In an ablation, grouped accuracy was 100.0 % without and 100.0 % with CLAHE, with a plain SVM trained on the real wells of four folds, so the figure is not comparable with section 8. CLAHE brought no gain, so the final models use unmodified crops.

## 5. Feature engineering (77 per well)

| Group | Features |
|---|---|
| Colour (18) | Mean and standard deviation in RGB, HSV and LAB |
| GLCM (10) | Contrast, homogeneity, energy, correlation, entropy at distances 2 and 6 |
| LBP (18) | Uniform local binary pattern histogram |
| Agglutination (7) | Laplacian variance, edge density, local deviation, Otsu separation, dark fraction, clump count, largest clump |
| Drop only (24) | Blood share, distance between blood and reagent colour, boundary sharpness and length, largest clump; fine texture, Laplacian and local deviation in the centre and at the rim; noise-tolerant LBP |

The last group was added after the error analysis. It ignores tile, drop outline and reflections. Fine clumping often shows only near the rim, so rim and centre are measured separately. One large clump is recognised by the strong colour difference and sharp boundary between blood and reagent.

## 6. Models

| Model | Setup |
|---|---|
| SVM | RBF kernel, C and gamma tuned, Platt calibration on whole capture groups |
| KNN | k and weighting tuned |
| Random forest | 300 trees, feature fraction and leaf size tuned |
| XGBoost | 200 regularised trees, depth and learning rate tuned, Platt calibration on whole capture groups |
| Custom CNN | Four convolution blocks (16 to 128 filters), global average pooling, dropout; 97,809 parameters |
| MobileNetV2 | ImageNet weights, first 14 blocks frozen, new head; 2,225,153 parameters |

All models are trained on the same 8,000 balanced slides (24,000 wells). The networks use label smoothing, AdamW, a reduce-on-plateau schedule, early stopping and checkpointing, and average their reading over four mirrored views. PyTorch is used because the M2 notebook already used it, although M1 had named TensorFlow. EfficientNetB0 was optional and was not trained.

All six models answer the same question, *is this well clumped?* The ABO/Rh rule turns three answers into one of eight groups.

## 7. The B- imbalance

### 1,000 training slides per blood group

The photos are split by capture group **first**. Then `src/synthesis.py` builds 1,000 slides for each of the eight groups, 8,000 in total, from the 349 training photos only:

1. The real training photos of the group are used unchanged.
2. The remaining slides combine one real Anti-A, one real Anti-B and one real Anti-D well from three different capture groups, following the rule of the blood group. Every capture group is equally likely, so a slide photographed 17 times does not dominate.
3. Each well is changed once, within safe limits: rotation up to 20 degrees, shift up to 5 %, zoom 0.92 to 1.10, flips, brightness and contrast up to 10 %.

The set is saved in `data/train_balanced/`; `manifest.csv` records the source of every well. Each reagent-by-state type has exactly 4,000 wells. Cross-validation builds a separate set for every fold from that fold's training photos.

| Technique | Status |
|---|---|
| Real-well recombination | Used for all groups, training only |
| Safe geometric and mild photometric changes | Used, training only |
| Hue or colour shift | Never: reagent colour is meaningful |
| Blur, shear, elastic warping | Never: could create or erase clumps |
| GAN or diffusion | Never: one independent B- slide cannot teach a generator what varies between slides, and invented clumps could be biologically wrong |

**8,000 slides are not 8,000 independent samples.** They are new combinations of wells from 349 photos. Smooth Anti-D wells, which every Rh-negative slide needs, come from only eight capture groups.

**Ablation**, grouped 5-fold cross-validation. When B- is tested, no B- photo is in training:

| Strategy | Accuracy | Macro F1 | B- correct |
|---|---|---|---|
| No balancing | 98.2 % | 86.0 % | 0 of 4 |
| Class weights | 98.2 % | 86.0 % | 0 of 4 |
| Image augmentation + oversampling | 98.6 % | 86.1 % | 0 of 4 |
| Real-well recombination | 99.5 % | 98.0 % | 4 of 4 |
| Well-level SVM, oversampled wells (previous version) | 99.8 % | 98.6 % | 4 of 4 |
| Well-level SVM, 1,000 slides per class (chosen) | 99.8 % | 98.6 % | 4 of 4 |

Augmentation cannot help when a class has a single slide. Learning *wells* instead of *groups* can, because smooth Anti-A, clumped Anti-B and smooth Anti-D all occur in other groups.

**What this does not prove.** B- was recognised on one slide. That shows the method can work; it does not measure a B- success rate.

## 8. Results

| Model | Type | CV accuracy | CV precision | CV recall | CV F1 | Test accuracy, end-to-end | Test F1 |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | ML | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 100.0 % | 100.0 % |
| KNN | ML | 99.6 % | 97.0 % | 99.8 % | 98.3 % | 99.1 % | 98.4 % |
| Random Forest | ML | 99.6 % | 95.8 % | 99.8 % | 97.4 % | 99.1 % | 98.4 % |
| XGBoost | ML | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 99.1 % | 98.4 % |
| Custom CNN | DL | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 99.1 % | 98.4 % |
| MobileNetV2 | DL | 99.5 % | 99.3 % | 99.7 % | 99.5 % | 100.0 % | 100.0 % |

CV: grouped 5-fold, all 565 photos, annotated wells. End-to-end: 111 held-out photos, automatic well detection. Precision, recall and F1 are macro averages.

The differences between models are a few photos and are not statistically meaningful. For SVM (RBF), the 95 % Wilson interval for whole capture groups is 96.9 % to 99.9 % in cross-validation.

### Uncertainty warning

A result carries a warning when any well is below 80 % confidence, when a reagent colour does not fit its position (for example yellow Anti-B reagent in the Anti-D place), or when the best model of the other family does not confirm the reading. The second model only adds the warning; it never changes the blood group.

| Model | Photos misread in CV | Misread with warning | Misread without warning | Photos with warning |
|---|---|---|---|---|
| SVM (RBF) | 1 of 565 | 1 | 0 | 8 |
| KNN | 2 of 565 | 1 | 1 | 6 |
| Random Forest | 2 of 565 | 1 | 1 | 13 |
| XGBoost | 1 of 565 | 0 | 1 | 5 |
| Custom CNN | 1 of 565 | 1 | 0 | 8 |
| MobileNetV2 | 3 of 565 | 3 | 0 | 6 |

### M2 baseline checked again

101 of the 113 test photos in the M2 random split share a capture group with training photos.

| Model | Features | M2 random split | Grouped 5-fold | B- correct, grouped |
|---|---|---|---|---|
| SVM (RBF) | RGB | 96.5 % | 88.1 % | 0 of 4 |
| KNN (k=5) | RGB | 94.7 % | 84.4 % | 0 of 4 |
| SVM (RBF) | RGB after CLAHE | 95.6 % | 91.7 % | 0 of 4 |
| KNN (k=5) | RGB after CLAHE | 96.5 % | 87.4 % | 0 of 4 |

M2 reported 98.23 % (SVM) and 94.69 % (KNN). KNN is reproduced exactly. The SVM setting behind 98.23 % is not in the shared notebook; default settings give 96.46 %.

### Error analysis

| Photo | Misread by |
|---|---|
| `B_Positive_010` | SVM (RBF) (warned), KNN, Random Forest, XGBoost, Custom CNN (warned) |
| `A_Positive_033` | KNN (warned) |
| `B_Positive_066` | Random Forest (warned) |
| `A_Positive_001` | MobileNetV2 (warned) |
| `A_Positive_002` | MobileNetV2 (warned) |
| `A_Positive_003` | MobileNetV2 (warned) |

`warned` means that the user sees the uncertainty warning. See `reports/model_comparison/error_examples.png`.

The three photos that motivated the changes, read by models that never saw their capture group:

| Photo | Problem | SVM (RBF) | KNN | Random Forest | XGBoost | Custom CNN | MobileNetV2 |
|---|---|---|---|---|---|---|---|
| `B_Positive_010` | Very fine clumping | B- (wrong), warning | B- (wrong) | B- (wrong) | B- (wrong) | B- (wrong), warning | B+, warning |
| `A_Positive_001` | One large clump in clear reagent | A+, warning | A+ | A+, warning | A+ | A+, warning | AB+ (wrong), warning |
| `B_Positive_066` | Swapped, unusual reagent colour | B+, warning | B+, warning | B- (wrong), warning | B+, warning | B+, warning | B+, warning |

**Disclosure:** `B_Positive_010` belongs to the test set. It was named in the task for this version, so the test score is not fully blind for the new features. The features themselves were compared on training and validation photos only.

## 9. Testing

See `TESTING_REPORT.md`: 84 passed, 0 failed, 0 skipped.

## 10. Limitations

- One independent B- slide, two A- groups and few Rh-negative slides overall.
- One phone camera, one tile type, one period of a week in April 2026.
- Donor identity is unknown, so different slides of one donor may be in different splits.
- Wells must be ordered Anti-A, Anti-B, Anti-D; a wrong order is noticed only when the reagent colour is visible. There is no control well.
- Confidence scores are model scores, not clinical probabilities.
- Milestone 1 mentioned four reagent zones; the dataset has three.

## 11. M3 evidence

| Requirement | Evidence |
|---|---|
| Working solution | `src/`, `models/`, `app/`, notebook |
| Testing and validation | `tests/`, `TESTING_REPORT.md`, `reports/` |
| Technical documentation | This file and `presentations/M3_Documentation.pptx` |
| Version history | `VERSION_HISTORY.md` |
