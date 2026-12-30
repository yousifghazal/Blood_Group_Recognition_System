# Version history

Dates of versions 1.0 and 2.0 are not recorded in the supplied files. Development after M2 was done as one body of work; versions 3.0 and 4.0 separate it by milestone content, not by calendar date.

## Version 1.0: Milestone 1, proposal
**Delivered:** problem statement, stakeholders, scope, requirements, decision table, schedule, target above 90 % accuracy.
**Planned:** Mendeley (565) and ABO-BTI (432) datasets; SVM, KNN and CNN; TensorFlow.

## Version 2.0: Milestone 2, baseline prototype
**Delivered:** dataset check, LAB-CLAHE, cropping from YOLO-format label files, RGB features, SVM (98.23 % reported) and KNN (94.69 % reported). The shared notebook also contains later experiments with GLCM and LBP features and MobileNetV2 features.
**Planned:** GLCM features, CNN, B- balancing.

## Version 3.0: Milestone 3, development and implementation
**Added**
- Modular `src/` package, reproducible scripts, saved models
- Automatic well detection for new photos
- 53 features per well; SVM, KNN, random forest and XGBoost with tuning
- Custom CNN and MobileNetV2 (PyTorch, as in the M2 notebook)
- Well balancing and real-well recombination for B-
- pytest suite and testing report

**Changed**
- Random split replaced by capture-group split, because the old split leaked near-identical photos
- Eight-class prediction replaced by per-well prediction plus the ABO/Rh rule

**Fixed during development**
- Well detector missed pale Anti-A drops: hysteresis threshold added
- Fingers at the image corner taken for a well: image-edge rule added
- Table shadow merged with an Anti-D drop: smaller closing size, chosen on training and validation photos
- Well balancing left strata unequal: corrected, and all classical models retrained

**Not done:** ABO-BTI validation (data not supplied), EfficientNetB0 (optional), GAN or diffusion images (unsuitable for one slide).

## Version 4.0: Milestone 4, final delivery
**Added:** six-page web application, final presentation, separate M3 and M4 documentation, updated Colab notebook, oral defence guide, reflection and evaluation templates, traceability matrix.
**Left to the team:** personal reflections, peer and self-evaluation, oral defence.

## Version 5.0: Balanced training set and error-driven fixes
**Added**
- 1,000 training slides per blood group (8,000), composed from real training wells after the split, with a manifest
- 24 features measured inside the drop only, for fine clumping and single large clumps
- Warning when a reagent colour does not fit its position; the app states why a result is uncertain
- Second opinion: the best model of the other family must confirm a reading, otherwise a warning is shown
- Uncertainty statistics for every model; tests for the training set, leakage and the new checks

**Changed**
- Well boxes are refined against the tile next to the drop: IoU above 0.75 for all wells rose from 489 to 559 of 565 photos
- SVM and XGBoost are calibrated on whole capture groups, so copies of one slide no longer inflate their confidence
- Networks use the saved set, label smoothing and mirrored views; shear was removed from the augmentation

**Changed results**
- SVM (99.8 %) and the custom CNN (99.8 %) kept their cross-validation accuracy; KNN and XGBoost gained one photo; random forest is unchanged
- MobileNetV2 went from 99.8 % to 99.5 %: three photos of one slide with a single large clump, all shown with a warning. The default model is now the SVM

**Fixed**
- Wells of two photos with swapped Anti-B and Anti-D labels enter the correct training pool
- Detection failed on a perfectly even background
- Windows slowed training down while its window was in the background

## Planned, not implemented
More Rh-negative slides, external validation, automatic reordering of wells by reagent colour, control-well check.
