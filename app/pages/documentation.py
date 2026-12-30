import streamlit as st
import ui
from src.results import load_json

ui.page("Project documentation", "How the system works, how it was tested and where its limits are.")
box = 'shape=box style="rounded,filled" fillcolor="#F8FAFC" color="#CBD5E1" fontname="Segoe UI" fontcolor="#0F172A" margin="0.18,0.1"'
st.subheader("System architecture and workflow")
st.graphviz_chart(f'''digraph {{ rankdir=LR; bgcolor=transparent; node [{box}]; edge [color="#475569" arrowsize=0.7];
 a [label="Slide photo\\nJPG or PNG"]; b [label="Validate, orient,\\nresize"]; c [label="Detect wells\\nAnti-A, Anti-B, Anti-D"];
 d [label="Colour, texture and\\nclumping features"]; e [label="Classical ML\\nSVM, KNN, RF, XGBoost"]; f [label="Deep learning\\nCNN, MobileNetV2"];
 g [label="Clumped or smooth\\nper well"]; h [label="ABO/Rh rule and\\nuncertainty check" fillcolor="#FFF1F2" color="#E11D48"];
 a->b->c->d->e->g->h; c->f->g; }}''', width="stretch")

a, b = st.columns(2, gap="large")
with a:
    st.subheader("Algorithms")
    st.markdown("""
- **RBF-SVM:** maximum-margin classifier, C and gamma tuned on validation data.
- **KNN:** majority vote of the most similar training wells.
- **Random forest and XGBoost:** ensembles of decision trees.
- **Custom CNN:** four convolution blocks trained from scratch.
- **MobileNetV2:** ImageNet features; last blocks and a new head are trained.
""")
    st.subheader("Decision rule")
    st.table({"Anti-A": ["Clumped", "Smooth", "Clumped", "Smooth"], "Anti-B": ["Smooth", "Clumped", "Clumped", "Smooth"], "ABO group": ["A", "B", "AB", "O"]})
    st.write("Anti-D clumped means Rh positive; smooth means Rh negative. A result is marked uncertain when any well is below 80 % confidence, when a reagent colour does not fit its position, or when a second model of the other type does not confirm the reading.")
with b:
    st.subheader("Technical stack")
    st.markdown("Python, OpenCV, scikit-image, scikit-learn, XGBoost, PyTorch, Streamlit and pytest.")
    st.subheader("Model evaluation")
    st.markdown("Photos of one capture group stay together in training, validation or test data. The training photos alone are then expanded to "
                "1,000 slides per blood group by combining real wells; validation and test photos stay as they are. Models are tuned on validation data, compared by "
                "grouped 5-fold cross-validation and checked once on held-out photos with automatic well detection.")
    st.page_link("pages/performance.py", label="Open the results", icon=":material/monitoring:")

st.subheader("Limitations")
st.markdown("""
- Only one independent B- slide exists in the dataset, so B- performance cannot be estimated reliably.
- All photos come from one phone and one type of tile. Other cameras, tiles and lighting are untested.
- Wells must be ordered Anti-A, Anti-B, Anti-D from left to right. A wrong order is noticed only when the reagent colour is visible.
- There is no control well, so an invalid test cannot be recognised.
- The system is not clinically validated or certified.
""")
st.subheader("Future work")
st.markdown("""
- Collect more Rh-negative slides, above all B-, from different donors.
- Test on an external set such as ABO-BTI, which M1 planned but which was not supplied for this milestone.
- Read reagent labels so the well order does not matter, and add a control-well check.
""")

st.subheader("Full documents")
docs = [("Milestone 3 documentation", "M3_DOCUMENTATION.md"), ("Milestone 4 documentation", "M4_DOCUMENTATION.md"), ("Testing report", "TESTING_REPORT.md"),
        ("Version history", "VERSION_HISTORY.md"), ("Requirements traceability", "REQUIREMENTS_TRACEABILITY.md")]
for title, f in docs:
    p = ui.ROOT / "documentation" / f
    if p.exists():
        with st.expander(title):
            st.markdown(p.read_text(encoding="utf-8"))
tests = load_json("testing/test_summary.json")
if tests:
    st.caption(f"Last recorded test run: {tests['passed']} passed, {tests['failed']} failed, {tests['skipped']} skipped ({tests['date']}).")
