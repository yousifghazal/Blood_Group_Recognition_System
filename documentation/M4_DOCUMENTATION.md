# Milestone 4 documentation: Final delivery, presentation and reflection

**Automated Blood Group Recognition System**, DA 360 Pattern Recognition, Yarmouk University.
Due week 15. Required evidence: final product, presentation or demo, individual oral defence, reflection report, peer and self-evaluation.

> Academic prototype. Not a certified medical device. Never use its output for transfusion or any other medical decision.

## 1. Final product

A web application that reads a slide photo and returns the blood group, connected to six trained models.

| Page | What it offers |
|---|---|
| Home | Project overview, interactive ABO/Rh rule with real wells, key figures |
| Blood group recognition | Upload, detected wells, state and confidence per well, final group, uncertainty warning, comparison of all models |
| Model performance | ML against DL, metrics, confusion matrices, classification reports, training curves, M2 check |
| Dataset explorer | Distribution, the 8,000 balanced training slides, B- analysis, example photos, preprocessing |
| Project documentation | Architecture, algorithms, limitations, full documents |
| About the project | Course, team, scope, milestones |

The default model is **SVM (RBF)**, chosen by grouped cross-validation and not by test results.

## 2. Final results

| Measure | SVM (RBF) |
|---|---|
| Grouped 5-fold cross-validation accuracy | 99.8 % (564 of 565 photos) |
| Misread in cross-validation without a warning | 0 of 565 photos |
| Held-out test accuracy, end-to-end | 100.0 % (111 of 111 photos) |
| Training set | 8,000 slides, 1,000 per blood group |
| M1 target | above 90 % |
| Prediction time | below the 3 s required in M1 (automated test) |

The test set is small (111 photos, 38 capture groups), and all data share one camera and tile type. Expect lower accuracy on other equipment.

## 3. Installation and execution

```
python -m venv .venv
.venv\Scripts\activate            (Windows)     source .venv/bin/activate   (macOS, Linux)
pip install -r requirements.txt
streamlit run app/app.py
```

The browser opens `http://localhost:8501`. The dataset is not needed to use the app; it is needed only for training. See `README.md`.

## 4. User guide

1. Open **Blood group recognition**.
2. Upload a JPG or PNG with the three drops fully visible, in the order Anti-A, Anti-B, Anti-D. Or choose a held-out test slide.
3. Check that the three boxes surround the drops.
4. Read the group, then the state of each well.
5. If the result is marked uncertain, retake the photo.

| Message | What to do |
|---|---|
| Unsupported file type / not a valid JPEG or PNG | Export the photo as JPG or PNG |
| Fewer than three wells found | Photograph from above with all drops away from the edges |
| Uncertain result | At least one well is below 80 % confidence; repeat the photo |
| Reagent found in the wrong position | Turn the slide so the order is Anti-A, Anti-B, Anti-D |

## 5. Presentation and demo

- Slides: `presentations/M3_M4_Final_Presentation.pptx`, with speaker notes.
- Demo script and questions: `ORAL_DEFENCE_GUIDE.md`.

## 6. Individual oral defence

Every member should be able to explain the whole pipeline, not only their own part. Suggested focus, based on the M1 team charter (the team assigns names):

| Role in M1 charter | Must be able to explain | Member |
|---|---|---|
| Data engineering | Capture groups, leakage, detection, augmentation | |
| Classical ML lead | Features, GLCM, SVM, KNN, tuning | |
| Deep learning lead | CNN, MobileNetV2, early stopping, curves | |
| Integration and QA | App, tests, metrics, limitations | |

## 7. Reflection, peer and self-evaluation

- `REFLECTION_REPORT.md`: project facts are written; personal reflections are left for each member.
- `PEER_SELF_EVALUATION.md`: blank forms. Nothing has been filled in on anyone's behalf.

## 8. Limitations and future work

- **B- evidence is one slide.** Collect B- slides from many donors before any claim about B-.
- Test on other cameras, tiles and an external set such as ABO-BTI.
- Recognise reagents by colour so well order does not matter. The two photos with swapped labels show why.
- Add a control well to detect invalid tests.
- Clinical use would need certified equipment, a clinical study and regulatory approval.

## 9. Delivery checklist

| Item | Location | Status |
|---|---|---|
| Final product | `app/`, `src/`, `models/` | Ready |
| Presentation | `presentations/M3_M4_Final_Presentation.pptx` | Ready |
| M3 and M4 documentation | `documentation/`, `presentations/` | Ready |
| Notebook | `notebooks/Blood_Group_Recognition_M3_M4.ipynb` | Ready |
| Oral defence | `ORAL_DEFENCE_GUIDE.md` | Guide ready; defence by each member |
| Reflection | `REFLECTION_REPORT.md` | **Team must complete personal parts** |
| Peer and self-evaluation | `PEER_SELF_EVALUATION.md` | **Team must complete** |
