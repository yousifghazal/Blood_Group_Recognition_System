import streamlit as st
import ui
from src.classification_logic import states_to_group
from src.config import DISPLAY, REAGENTS
from src.inference import available_models, default_model
from src.results import all_models, load_json

ui.page("Automated Blood Group Recognition System",
        "Three drops of blood, three reagents. Wherever the blood clumps, the antigen is present. "
        "This project reads that pattern from a photo and names the ABO/Rh blood group.")

st.subheader("Try the rule yourself")
cols = st.columns([1, 1, 1, 1.1], gap="medium")
states = []
for i, (c, r) in enumerate(zip(cols, REAGENTS)):
    with c:
        slot = st.empty()
        s = st.segmented_control(r, ["Smooth", "Clumped"], default="Clumped" if i != 1 else "Smooth",
                                 key=f"well{i}", required=True)
        states.append(int(s == "Clumped"))
        f = ui.ASSETS / f"well_{i}_{states[-1]}.jpg"
        if f.exists():
            slot.image(str(f), width="stretch")
with cols[3]:
    st.markdown(f"<div class='group' aria-live='polite'>{DISPLAY[states_to_group(*states)]}</div>", unsafe_allow_html=True)
    st.write("Anti-A and Anti-B decide the ABO group. Anti-D decides the Rh factor. The drops shown are real wells from the dataset.")
    st.page_link("pages/recognition.py", label="Analyse a slide photo", icon=":material/upload:")

data, bal, models = load_json("dataset_analysis/dataset.json"), load_json("dataset_analysis/balancing.json"), all_models()
if data and bal and models:
    try:
        best = default_model()
    except FileNotFoundError:
        best = next(iter(models))
    e = models[best].get("cv") or models[best]["test_end_to_end"]
    ui.facts([(data["n_images"], "annotated slide photos"), (data["n_slides"], "independent capture groups"),
              (f"{bal['n_train']:,}", f"balanced training slides, {bal['per_class']:,} per blood group"), (len(available_models()), "trained models ready to use"),
              (f"{e['accuracy']:.1%}", f"cross-validated accuracy, {best}, on capture groups it never saw")])
else:
    ui.missing("Results are", "python scripts/train_ml.py")

a, b = st.columns(2, gap="large")
with a:
    st.subheader("What the system does")
    st.markdown("1. Finds the three reagent wells in the photo.\n2. Measures colour, texture and clumping in each well.\n"
                "3. Classifies each well as clumped or smooth.\n4. Applies the ABO/Rh rule and flags uncertain results.")
with b:
    st.subheader("Look further")
    st.page_link("pages/performance.py", label="Compare classical ML with deep learning", icon=":material/monitoring:")
    st.page_link("pages/dataset.py", label="See the dataset and the B- problem", icon=":material/dataset:")
    st.page_link("pages/documentation.py", label="Read how it works", icon=":material/description:")
    st.page_link("pages/about.py", label="Meet the team and milestones", icon=":material/groups:")
st.markdown(f"<div class='note' role='note'>{ui.DISCLAIMER}</div>", unsafe_allow_html=True)
