import streamlit as st
import ui

ui.page("About the project", "A semester project for DA 360 Pattern Recognition at Yarmouk University, supervised by د. محمد أشرف علي العتوم.")
a, b = st.columns(2, gap="large")
with a:
    st.subheader("Team")
    for n in ("يوسف أمين يوسف غزال", "سمير محمود سمير التينة", "يارا مازن عبدالمنعم الخزاعلة", "سيدرا ناصر العاسمي", "مرح فواز حمد الخريشه"):
        st.markdown(f"- {n}")
with b:
    st.subheader("Scope")
    st.markdown("**Included:** well detection, feature extraction, a comparison of SVM, KNN and CNN models, and this web application.\n\n"
                "**Not included:** laboratory hardware, hospital databases and clinical certification.")
st.subheader("Milestones")
for title, text in (("M1: Proposal", "Problem, objectives, requirements and a target of more than 90 % accuracy."),
                    ("M2: Baseline prototype", "CLAHE, well cropping from label files, RGB features, SVM and KNN baselines."),
                    ("M3: Development and implementation", "Automatic well detection, texture features, six models, leakage-free evaluation, B- strategy, tests and this application."),
                    ("M4: Final delivery", "Final product, presentation and demo, oral defence, reflection, and peer and self-evaluation.")):
    st.markdown(f"**{title}**  \n{text}")
st.markdown(f"<div class='note' role='note'>{ui.DISCLAIMER}</div>", unsafe_allow_html=True)
