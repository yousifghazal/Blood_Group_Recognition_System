# Requirements traceability matrix

## Milestone 3

| Requirement | Component | Source | Test evidence | Documentation | Status |
|---|---|---|---|---|---|
| Working solution | Photo-to-group pipeline and app | `src/inference.py`, `app/` | T-09 to T-12 | `M3_DOCUMENTATION.md` 2 to 6 | Complete |
| Testing and validation | pytest suite, grouped CV, held-out test | `tests/`, `src/evaluation.py` | 84 passed, 0 failed, 0 skipped | `TESTING_REPORT.md` | Complete |
| Technical documentation | Document and slides | `documentation/`, `presentations/` | Not applicable | `M3_DOCUMENTATION.md`, `M3_Documentation.pptx` | Complete |
| Version history | Versions 1.0 to 4.0 | `documentation/` | Not applicable | `VERSION_HISTORY.md` | Complete |

## Milestone 4

| Requirement | Component | Source | Test evidence | Documentation | Status |
|---|---|---|---|---|---|
| Final product | Web application, six models | `app/`, `models/` | T-12 | `M4_DOCUMENTATION.md` 1 to 4 | Complete |
| Presentation and demo | Slides, demo script | `presentations/M3_M4_Final_Presentation.pptx` | Not applicable | `ORAL_DEFENCE_GUIDE.md` | Material ready; team presents |
| Individual oral defence | Questions and answers | `documentation/` | Not applicable | `ORAL_DEFENCE_GUIDE.md` | Material ready; each member defends |
| Reflection report | Facts and personal section | `documentation/` | Not applicable | `REFLECTION_REPORT.md` | Personal section to be completed by team |
| Peer evaluation | Blank form | `documentation/` | Not applicable | `PEER_SELF_EVALUATION.md` | To be completed by team |
| Self-evaluation | Blank form | `documentation/` | Not applicable | `PEER_SELF_EVALUATION.md` | To be completed by team |

## Functional requirements from M1 and M2

| ID | Requirement | Component | Test | Status |
|---|---|---|---|---|
| FR-1 | Load JPEG or PNG | `preprocessing.py` | T-01, T-02 | Complete |
| FR-2 | Isolate Anti-A, Anti-B and Anti-D wells | `roi_extraction.py` | T-04 | Complete, now without label files |
| FR-3 | Detect clumping per well | `feature_extraction.py`, models | T-05, T-10 | Complete |
| FR-4 | Classify eight groups | `classification_logic.py` | T-06, T-11 | Complete; B- shown on one slide only |
| NFR-1 | Prediction below 3 s | `inference.py` | T-11 | Complete |
| NFR-2 | Normalise lighting | `preprocessing.py` (CLAHE), detector colour reference | T-03 | Complete; CLAHE not used by final models (ablation) |
| Advisor | 1,000 training images per blood group | `synthesis.py`, `data/train_balanced/` | T-07, T-08, T-13 | Complete: 8,000 slides from real training wells |
| Target | Accuracy above 90 % | All models | Cross-validation | Met on this dataset |

M1 mentioned four reagent zones. The dataset contains three, so three are implemented.
