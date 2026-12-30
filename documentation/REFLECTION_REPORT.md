# Reflection report

Sections 1 to 7 summarise project facts. Section 8 is for each member's own words and is intentionally blank.

## 1. What was achieved
A working system from photo to blood group: automatic well detection, six trained models, a web application, automated tests and documentation. SVM (RBF) reached 99.8 % (564 of 565 photos) accuracy in grouped cross-validation, above the 90 % target of M1.

## 2. Technical challenges
- **Hidden repetition.** 565 photos turned out to be 180 capture groups. 101 of 113 M2 test photos had a sibling in the training data.
- **No detector for new photos.** M2 depended on label files. Pale blue reagent, fingers and shadows made detection harder than expected.
- **Small differences between models.** With so few errors, one photo changes the ranking.

## 3. The B- challenge
The four B- photos show one slide. Augmentation, class weights and oversampling did not recognise it when it was unseen (0 of 4). Combining real wells from other groups did (4 of 4), and so did predicting each well separately. This still rests on one slide.

## 4. Classical ML and deep learning
Both reach similar accuracy. Classical models train in seconds, are small and use features that can be explained. The networks need no hand-made features but take longer to train. With this amount of data, deep learning gave no clear advantage.

## 5. What worked and what did not
| Worked | Did not work or did not help |
|---|---|
| Splitting by capture group | Random image split: optimistic by up to 10 percentage points |
| Predicting wells, then applying the rule | Direct 8-class prediction for B- |
| Texture and clumping features | RGB averages alone |
| Recombining real wells | Image augmentation as a cure for one B- slide |

## 6. Limitations
One camera, one tile type, few Rh-negative slides, one B- slide, unknown donors, no control well, no clinical validation.

## 7. Lessons learned and future improvements
Audit the data before modelling. Ask what an accuracy figure was measured on. Prefer more real samples to more augmentation. Next: collect B- slides, validate on other equipment, recognise reagents by colour.

## 8. Personal reflections (each member completes one)

**Name:** ______________________

1. My main contribution was: ______________________
2. The hardest part for me was: ______________________
3. Something I learned: ______________________
4. What I would do differently: ______________________
5. How we worked as a team: ______________________

*(Copy this block for each of the five members.)*
