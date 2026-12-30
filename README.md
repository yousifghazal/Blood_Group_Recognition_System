# Automated Blood Group Recognition System

DA 360 Pattern Recognition, Yarmouk University. Milestones 3 and 4.

Reads a photo of a blood typing slide, detects the Anti-A, Anti-B and Anti-D wells, decides whether each is clumped or smooth, and returns one of eight ABO/Rh groups.

> **Academic prototype. Not a certified medical device. Never use its output for medical decisions.**

## Results

| Model | Type | CV accuracy | CV precision | CV recall | CV F1 | Test accuracy, end-to-end | Test F1 |
|---|---|---|---|---|---|---|---|
| SVM (RBF) | ML | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 100.0 % | 100.0 % |
| KNN | ML | 99.6 % | 97.0 % | 99.8 % | 98.3 % | 99.1 % | 98.4 % |
| Random Forest | ML | 99.6 % | 95.8 % | 99.8 % | 97.4 % | 99.1 % | 98.4 % |
| XGBoost | ML | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 99.1 % | 98.4 % |
| Custom CNN | DL | 99.8 % | 97.5 % | 99.9 % | 98.6 % | 99.1 % | 98.4 % |
| MobileNetV2 | DL | 99.5 % | 99.3 % | 99.7 % | 99.5 % | 100.0 % | 100.0 % |

CV is grouped 5-fold cross-validation: photos of one slide never appear in both training and test data. End-to-end uses 111 held-out photos with automatic well detection. **B- is represented by a single slide**, so its result is a demonstration, not a rate.

## Run the web application

Python 3.10 or newer. Trained models are included; the dataset is not needed.

**Windows:** double-click `run_app.bat`. The first run installs the packages; then the site opens in the browser. Close the window to stop it.

Photos to try are in `Test_Images/`: one held-out slide per blood group, and the file name is the correct answer. Arabic quick start: `START_HERE.txt`.

Or by hand:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`.

## Dataset setup (training only)

Pass the dataset zip to the first command below. It is unpacked into `data/raw/`; the zip itself is not changed. If the photos are already extracted anywhere below `data/`, leave `--zip` out. To keep the data elsewhere, set the `BGRS_DATA` environment variable.

### The balanced training set

`prepare_data.py` first splits the 565 photos by capture group into 349 training, 105 validation and 111 test photos. Only then does it write **1,000 training slides per blood group (8,000 in total)** to `data/train_balanced/<class>/`, with `manifest.csv` recording the source photo and the exact change of every well.

- The real training photos of a group come first, unchanged. The rest combine three real wells from three different capture groups that follow the group's Anti-A / Anti-B / Anti-D rule.
- Allowed changes: rotation up to 20 degrees, shift up to 5 %, zoom 0.92 to 1.10, flips, brightness and contrast up to 10 %.
- Never used: hue or colour shifts, blur, shear, warping, GAN or diffusion images.
- Each reagent-by-state type ends with 4,000 wells, 24,000 in total.
- Validation and test photos are real and never enter this folder. Every cross-validation fold builds its own set from its own training photos.

## Train again

```
python scripts/prepare_data.py --zip "C:/path/to/Blood group slide image dataset.zip"
python scripts/train_ml.py
python scripts/train_dl.py MobileNetV2
python scripts/train_dl.py "Custom CNN"
python scripts/train_dl.py MobileNetV2 --cv
python scripts/train_dl.py "Custom CNN" --cv
python scripts/evaluate_end_to_end.py
python scripts/make_reports.py
python scripts/run_tests.py
```

A GPU is used when available. The networks also train on a CPU, at roughly 20 to 100 seconds per epoch on the laptop used here.

## Rebuild the notebook and the PowerPoint documents

```
pip install python-pptx nbformat
python scripts/build_notebook.py
python scripts/build_decks.py
python scripts/build_doc_decks.py
```

`build_doc_decks.py` turns the Markdown files in `documentation/` into slides, so edit the text there. It overwrites the reflection and evaluation files: run it before the team fills them in.

## Predict from Python

```python
from src.inference import predict_slide
from src.preprocessing import load_image

r = predict_slide(load_image("app/samples/B_Negative.jpg"))
print(r.decision.group, r.decision.confidence, r.decision.uncertain)
```

## Test

```
python -m pytest
```

## Google Colab

Open `notebooks/Blood_Group_Recognition_M3_M4.ipynb`. It contains all source code and uses the same Google Drive folder as the Milestone 2 notebook.

## Folder structure

```
app/             Streamlit web application, sample slides
src/             Pipeline modules
data/            Dataset, balanced training set and caches (not in version control)
scripts/         Data preparation, training, reports, slides, notebook
models/          Six trained models and metadata.json
tests/           pytest suite
reports/         Results, figures, confusion matrices, training curves, test results
documentation/   M3 and M4 documentation, testing, reflection, oral defence, traceability
presentations/   Final presentation and all documentation as PowerPoint
notebooks/       M3/M4 notebook and the original M2 notebook
```
