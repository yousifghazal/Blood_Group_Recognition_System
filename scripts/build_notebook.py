"""Generate notebooks/Blood_Group_Recognition_M3_M4.ipynb from the real project files."""
import nbformat as nbf
from _common import REPORTS_DIR

ROOT = REPORTS_DIR.parent
nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s.strip()))

md("""# Automated Blood Group Recognition System: Milestones 3 and 4
DA 360 Pattern Recognition, Yarmouk University

This notebook continues the Milestone 2 notebook (kept as `M2_original.ipynb`). It runs on Google Colab or locally.
It contains the full source code, so no other file is needed except the dataset.

**Academic prototype. Never use the output for medical decisions.**""")
md("""## 1. Setup
On Colab, put the extracted dataset folder in Google Drive exactly as in Milestone 2. A GPU is optional.
Set `RETRAIN = True` to train everything again; otherwise saved results are reused when they exist.""")
code("""
import os, subprocess, sys
from pathlib import Path
RETRAIN = False
IN_COLAB = "google.colab" in sys.modules or Path("/content").exists()
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "opencv-python-headless", "scikit-image", "xgboost", "streamlit"], check=True)
    os.environ.setdefault("BGRS_DATA", "/content/drive/MyDrive/Blood group slide image dataset")
    PROJECT = Path("/content/Blood_Group_Recognition_System")
else:
    PROJECT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
for d in ("src", "scripts", "models", "reports", "data", "app/samples", "app/assets"):
    (PROJECT / d).mkdir(parents=True, exist_ok=True)
os.chdir(PROJECT); sys.path.insert(0, str(PROJECT))
WRITE_SOURCES = not (PROJECT / "src" / "inference.py").exists()

def add_source(rel, text):
    if WRITE_SOURCES:
        (PROJECT / rel).write_text(text, encoding="utf-8")

def run(script, *args, result=None):
    if result and Path(result).exists() and not RETRAIN:
        print("Reusing saved result:", result); return
    p = subprocess.run([sys.executable, "-W", "ignore", f"scripts/{script}", *args], capture_output=True, text=True, encoding="utf-8")
    print(p.stdout[-5000:]); assert p.returncode == 0, p.stderr[-3000:]
print("Project folder ready | Colab:", IN_COLAB)""")
md("## 2. Source code\nEach cell writes one project module when it is missing. In a local copy of the project the existing files are used.")
src = [f"src/{n}.py" for n in ("config", "runtime", "preprocessing", "roi_extraction", "classification_logic", "feature_extraction", "augmentation", "synthesis",
                               "dataset", "features_cache", "evaluation", "ml_models", "deep_learning", "inference", "results")]
for rel in ["src/__init__.py", *src, *(f"scripts/{n}.py" for n in ("_common", "prepare_data", "train_ml", "train_dl", "evaluate_end_to_end", "make_reports"))]:
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert "'''" not in text
    code(f"add_source({rel!r}, r'''{text}''')")
md("""## 3. Data audit
Photos of the same class taken within two minutes form one **capture group**. Whole groups go to train, validation or test, so near-identical photos never leak.
All four B- photos form a single group, which is held out for testing.
After the split, 1,000 balanced training slides per blood group are composed from real training wells.""")
code("""run("prepare_data.py", result="data/cache/features.npz")
import json, pandas as pd
from IPython.display import Image, display
d = json.load(open("reports/dataset_analysis/dataset.json"))
display(pd.DataFrame(d["table"])); print(d["bneg"]); print(d["detector"])""")
md("## 4. Classical models, Milestone 2 reproduction and the B- ablation")
code("""run("train_ml.py", result="reports/model_comparison/clahe_ablation.json")
m2 = json.load(open("reports/model_comparison/m2_reproduction.json"))
print(m2["test_images_whose_slide_is_in_train"], "of", m2["n_test"], "M2 test photos share a capture group with training data")
display(pd.DataFrame(m2["rows"]))
display(pd.DataFrame(json.load(open("reports/model_comparison/bneg_ablation.json"))))""")
md("## 5. Deep learning\nTraining on the 8,000 balanced slides with label smoothing, learning-rate schedule, early stopping and checkpointing.")
code("""for name, slug in (("Custom CNN", "cnn"), ("MobileNetV2", "mobilenetv2")):
    run("train_dl.py", name, result=f"reports/model_comparison/{slug}_test.json")
    run("train_dl.py", name, "--cv", result=f"reports/model_comparison/{slug}_cv.json")""")
md("## 6. Comparison and figures")
code("""run("evaluate_end_to_end.py")
run("make_reports.py")
from src.results import comparison_table
display(comparison_table().round(4))
for f in ("dataset_analysis/class_distribution.png", "dataset_analysis/balancing_wells.png", "dataset_analysis/bneg_augmentation.png",
          "model_comparison/model_comparison.png", "training_curves/custom_cnn.png", "training_curves/mobilenetv2.png"):
    display(Image(f"reports/{f}", width=850))""")
md("## 7. Predict a held-out B- slide")
code("""import matplotlib.pyplot as plt
from src.config import DISPLAY, REAGENTS
from src.inference import predict_slide
from src.preprocessing import load_image
r = predict_slide(load_image("app/samples/B_Negative.jpg"))
fig, ax = plt.subplots(1, 3, figsize=(8, 3))
for a, c, n, p in zip(ax, r.crops, REAGENTS, r.p_clumped):
    a.imshow(c); a.set_title(f"{n}: clumping {p:.2f}"); a.axis("off")
plt.show()
print(r.model, "->", DISPLAY[r.decision.group], "| uncertain:", r.decision.uncertain)""")
md("""## 8. Web application
Upload the project's `app` folder next to `src` and run `streamlit run app/app.py`. On Colab, start it in the background and open it with
`google.colab.output.serve_kernel_port_as_window(8501)`.""")
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}
out = ROOT / "notebooks" / "Blood_Group_Recognition_M3_M4.ipynb"
nbf.write(nb, out)
print("wrote", out.name, len(nb.cells), "cells")
