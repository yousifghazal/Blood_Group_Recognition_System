import cv2
import pandas as pd
import streamlit as st
import ui
from src.config import DISPLAY, REAGENTS
from src.inference import available_models, default_model, predict_slide
from src.preprocessing import ImageValidationError, decode_image, validate_upload
from src.roi_extraction import WellDetectionError

ui.page("Blood group recognition", "Upload a photo of a slide with three drops in the order Anti-A, Anti-B, Anti-D.", disclaimer=True)
names = available_models()
if not names:
    ui.missing("Trained models are", "python scripts/train_ml.py")
    st.stop()

left, right = st.columns([2, 1], gap="large")
with left:
    up = st.file_uploader("Slide photo (JPG, JPEG or PNG, up to 25 MB)", type=["jpg", "jpeg", "png"])
with right:
    model = st.selectbox("Model", names, index=names.index(default_model()))
    samples = sorted(ui.SAMPLES.glob("*.jpg"))
    options = ["None", *[s.stem for s in samples]]
    asked = st.query_params.get("sample", "None")  # e.g. /recognition?sample=B_Negative
    pick = st.selectbox("Or use a held-out test slide", options, index=options.index(asked) if asked in options else 0, disabled=up is not None)

if up is not None:
    name, data = up.name, up.getvalue()
elif pick != "None":
    name, data = f"{pick}.jpg", (ui.SAMPLES / f"{pick}.jpg").read_bytes()
else:
    st.info("Upload a photo or choose a test slide to see a result.")
    st.stop()

try:
    with st.spinner("Finding the wells and reading them..."):
        validate_upload(name, data)
        rgb = decode_image(data)
        r = predict_slide(rgb, model)
except ImageValidationError as e:
    st.error(str(e))
    st.stop()
except WellDetectionError as e:
    st.image(rgb, caption="Uploaded image", width="stretch")
    st.error(f"{e} Retake the photo from above so that all three drops are fully visible, away from the edges.")
    st.stop()

d = r.decision
annotated = r.image.copy()
t = max(3, annotated.shape[1] // 300)
for box, reagent, s in zip(r.boxes, REAGENTS, d.states):
    colour = (225, 29, 72) if s else (13, 148, 136)
    cv2.rectangle(annotated, box[:2], box[2:], colour, t)
    cv2.putText(annotated, reagent, (box[0], max(30, box[1] - 12)), cv2.FONT_HERSHEY_SIMPLEX, annotated.shape[1] / 1300, colour, t, cv2.LINE_AA)

img, res = st.columns([1.9, 1], gap="large")
with img:
    tabs = st.tabs(["Detected wells", "Uploaded image"])
    tabs[0].image(annotated, width="stretch")
    tabs[1].image(rgb, width="stretch")
with res:
    st.write("Predicted blood group")
    st.markdown(f"<div class='group'>{DISPLAY[d.group]}</div>", unsafe_allow_html=True)
    st.metric("Combined confidence", f"{d.confidence:.1%}", help="Product of the three well confidences. It is a model score, not a clinical probability.")
    if d.uncertain:
        st.warning("Uncertain result. " + " ".join(d.reasons) + " Retake the photo or repeat the test.")
    st.caption(f"{r.model}, {r.seconds:.2f} s")

st.subheader("Reading per well")
for c, crop, reagent, s, conf, p in zip(st.columns(3, gap="medium"), r.crops, REAGENTS, d.states, d.well_confidence, r.p_clumped):
    with c:
        st.image(crop, width=190)
        word = "Clumped" if s else "Smooth"
        st.markdown(f"**{reagent}**: <span class='state {word.lower()}'>{word}</span>, {conf:.1%} confident", unsafe_allow_html=True)
        st.progress(p, text=f"Clumping score {p:.2f}")

with st.expander("Compare all trained models on this photo"):
    rows = []
    with st.spinner("Running every model..."):
        for n in names:
            q = predict_slide(rgb, n)
            rows.append({"Model": n, "Blood group": DISPLAY[q.decision.group], "Combined confidence": f"{q.decision.confidence:.1%}",
                         "Uncertain": "Yes" if q.decision.uncertain else "No", "Seconds": round(q.seconds, 2)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
