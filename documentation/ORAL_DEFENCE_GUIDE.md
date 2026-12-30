# Oral defence guide and demo script

Use the answers to understand the project, then explain it in your own words.

## Six facts to remember

1. 565 photos, but only 180 independent capture groups.
2. All four B- photos show one slide.
3. Models read wells (clumped or smooth); a rule gives the blood group.
4. SVM (RBF): 99.8 % (564 of 565 photos) in grouped cross-validation, 100.0 % (111 of 111 photos) on held-out photos.
5. 8,000 training slides, 1,000 per blood group, composed from the wells of 349 training photos.
6. Academic prototype, not a medical device.

## Project

**Why is this pattern recognition?** Clumping is a visual pattern. We extract features or learn them, then classify.

**What changed since M2?** Automatic well detection, texture features, six models, capture-group splits, a B- strategy, tests and a web application.

**How does the rule work?** Anti-A and Anti-B give the ABO group; Anti-D gives Rh. Example: smooth, clumped, smooth is B-.

**Why classify wells and not eight classes?** Each well has only two states, with hundreds of examples. An 8-class model needs examples of every group, and B- has one slide.

## Features and GLCM

**What is GLCM?** A table counting how often pairs of grey levels occur at a given distance and direction. It describes texture.

**What do its measures mean?** Contrast: difference between neighbours, high when clumped. Homogeneity: similarity of neighbours, high when smooth. Energy: uniformity. Correlation: linear dependence of neighbours. Entropy: disorder.

**Why HSV and LAB as well as RGB?** They separate colour from brightness, so they are less sensitive to lighting.

**Why no CLAHE in the final models?** We tested it. It brought no gain, so we kept the simpler option.

## Models

**SVM?** Finds the boundary with the widest margin. The RBF kernel allows curved boundaries. C controls tolerance of errors; gamma controls how far one example's influence reaches.

**KNN?** Votes among the k nearest training wells. Simple, but sensitive to scaling and to the training sample. It read 4 of 4 B- photos in the held-out test.

**Why scale features?** SVM and KNN use distances, so large-valued features would dominate. The scaler is fitted on training data only.

**CNN?** Learns filters from pixels. Ours has four blocks and 97,809 parameters.

**MobileNetV2?** A light network using depthwise separable convolutions and inverted residuals, pre-trained on ImageNet. We freeze the first blocks and train the last ones, because we have little data.

**Early stopping?** Training stops when validation loss stops improving, and the best checkpoint is kept.

**Which model is best?** SVM (RBF) is the default by cross-validation, but the leading models differ by a few photos. That is not a significant difference.

## Augmentation, B- and leakage

**Which augmentations, and why not all?** Small rotation, shift, zoom, flips, brightness, contrast. We do not change hue, since reagent colour matters, or shear, warp and blur, since that could create or erase clumps.

**Did augmentation solve B-?** No. In the ablation it read 0 of 4 unseen B- photos. Augmented copies of one slide are still one slide.

**What helped?** Predicting wells, and combining real wells from other groups: 4 of 4.

**How did you get 1,000 images per class?** We split the photos first. Then we combined real Anti-A, Anti-B and Anti-D wells from different training slides that follow the rule of the group, with small safe changes. Validation and test photos stay untouched.

**Are 8,000 images 8,000 samples?** No. They are combinations of wells from 349 photos. They balance the training, but they add no new donors or slides.

**Why did the earlier augmentation hurt, and this one does not?** Copies of whole photos repeat the few rare slides. Combining wells gives every group many different sources, and every capture group is equally likely.

**Why not a GAN?** It needs many varied examples. From one slide it would copy or invent patterns.

**Can you claim B- works?** Only that it was recognised on one unseen slide. We cannot state a rate.

**What is data leakage?** Information from test data reaching training. In M2, 101 of 113 test photos had a sibling photo in training.

**How did you prevent it?** We split by capture group before augmentation, never augment validation or test photos, and check it with an automated test.

**Was the M2 result wrong?** It was measured correctly on a split that was too easy. With grouped splits the same recipe gives 88.1 % for SVM and 84.4 % for KNN.

## Metrics

**Accuracy, precision, recall, F1?** Accuracy: share correct. Precision: of those predicted as a group, how many are right. Recall: of those in a group, how many were found. F1: harmonic mean of precision and recall.

**Why macro F1?** It counts every group equally, so a rare group is not hidden by common ones.

**Is a score near 100 % on the test set realistic?** It is 111 photos from 38 groups, all from one camera. The 95 % interval still allows errors, and other equipment would probably do worse.

## Web application and limits

**Is it connected to real models?** Yes. It loads the saved files in `models/`. Automated tests check predictions through the interface.

**How is uncertainty handled?** If any well is below 80 % confidence, a reagent colour does not fit its position, or a second model of the other type disagrees, the result is marked uncertain and the reason is shown.

**Main limits?** One B- slide, one camera, fixed reagent order, no control well, no clinical validation.

**Was any test result influenced by development?** Yes, in two places. A detector rule was added after a B- test photo failed, and the test photo `B_Positive_010` was a known error when the new features were designed. We disclose both.

## Demo script (about 5 minutes)

Before starting: run `streamlit run app/app.py`, open every page once, and analyse one slide so the model is loaded.

| Time | Show | Say |
|---|---|---|
| 0:00 | Home, switch Anti-B to clumped | "This is the rule the system applies. A+ becomes AB+." |
| 0:45 | Recognition, test slide `B_Negative` | "This slide was never used for training. Smooth, clumped, smooth: B-." |
| 1:45 | Upload an O+ photo | "The wells are found automatically." |
| 2:30 | Compare all trained models | "Six models answer the same question." |
| 3:00 | Upload a photo without a slide | "The system refuses instead of guessing." |
| 3:30 | Performance, confusion matrix | "Photos of one slide never cross the split." |
| 4:15 | Dataset, B- ablation | "Augmentation alone did not solve B-." |
| 4:45 | Disclaimer | "This is an academic prototype." |

If the app fails, use the screenshots in the presentation.
