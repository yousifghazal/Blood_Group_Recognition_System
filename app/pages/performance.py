import pandas as pd
import altair as alt
import streamlit as st
import ui
from src.config import CLASSES, DISPLAY
from src.results import all_models, comparison_table, load_json

ui.page("Model performance", "Every model is scored the same way: photos of one capture group never appear in both training and test data.")
models = all_models()
if not models:
    ui.missing("Model results are", "python scripts/train_ml.py")
    st.stop()

t = comparison_table()
ds, bal = load_json("dataset_analysis/dataset.json"), load_json("dataset_analysis/balancing.json")
st.subheader("Classical ML and deep learning compared")
long = t.melt("Model", ["CV accuracy", "End-to-end test accuracy"], "Measure", "Accuracy").dropna()
ui.bars(long, "Model", "Accuracy", "Measure", fmt=".1%", height=300, sort=list(t.Model))
pct = {c: st.column_config.NumberColumn(format="percent") for c in t.columns if c.startswith(("CV", "Test", "End")) and t[c].dtype == float}  # counts stay whole numbers
st.dataframe(t, hide_index=True, width="stretch", column_config=pct)
st.caption(f"CV: grouped 5-fold cross-validation over all {ds['n_images']} photos, with annotated well boxes. "
           "End-to-end: held-out test photos with automatic well detection, as in the recognition page. Precision, recall and F1 are macro averages. "
           f"All models are trained on {bal['per_class']:,} slides per blood group ({bal['n_train']:,}); each cross-validation fold builds its own set from its own training photos.")

st.subheader("One model in detail")
name = st.selectbox("Model", list(models))
r = models[name]
views = {"Cross-validation": r.get("cv"), "Test, annotated wells": r["test"], "Test, end-to-end": r["test_end_to_end"]}
view = st.segmented_control("Evaluation", [k for k, v in views.items() if v], default="Test, end-to-end", required=True)
m = views[view]
ui.facts([(f"{m['accuracy']:.1%}", "accuracy"), (f"{m['macro_precision']:.1%}", "macro precision"), (f"{m['macro_recall']:.1%}", "macro recall"),
          (f"{m['macro_f1']:.1%}", "macro F1"), (f"{m['slide_ci95'][0]:.0%} to {m['slide_ci95'][1]:.0%}", f"95% interval, {m['n_slides']} capture groups")])
u = (r.get("cross_check") or {}).get({"Cross-validation": "cv", "Test, end-to-end": "test_end_to_end"}.get(view))
if u:
    st.write(f"**Uncertainty warning:** shown for {u['n_uncertain']} of {u['n_images']} photos. Misread photos: {u['n_errors']}, of which "
             f"**{u['confident_errors']} without a warning**. A warning appears when a well is below 80 % confidence, when a reagent colour does not fit "
             f"its position, or when the second model, {r['cross_check']['checker']}, does not confirm the reading.")
a, b = st.columns([1.15, 1], gap="large")
with a:
    st.markdown("**Confusion matrix** (number of photos)")
    ui.confusion(m["confusion"])
with b:
    st.markdown("**Classification report**")
    rep = pd.DataFrame([{"Blood group": DISPLAY[c], "Precision": m["report"][c]["precision"], "Recall": m["report"][c]["recall"],
                         "F1": m["report"][c]["f1-score"], "Photos": int(m["report"][c]["support"])} for c in CLASSES])
    st.dataframe(rep, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("Precision", "Recall", "F1")})
    st.caption("B- has 4 photos of a single slide, so its row shows whether that one slide was recognised, not a reliable rate.")

if r.get("history"):
    st.markdown("**Training curves**")
    h = pd.DataFrame(r["history"])
    for c, (k, title) in zip(st.columns(2, gap="large"), (("loss", "Loss"), ("acc", "Well accuracy"))):
        d = h.melt("epoch", [f"train_{k}", f"val_{k}"], "Set", title).replace({f"train_{k}": "Training", f"val_{k}": "Validation"})
        ch = alt.Chart(d).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=45)).encode(
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, grid=False, format="d")),
            y=alt.Y(f"{title}:Q", title=title, scale=alt.Scale(zero=k == "loss"), axis=alt.Axis(gridColor="#E2E8F0", domain=False)),
            color=alt.Color("Set:N", scale=alt.Scale(domain=["Training", "Validation"], range=[ui.ROSE, ui.TEAL]), legend=alt.Legend(title=None, orient="top")),
            tooltip=["epoch", "Set", alt.Tooltip(f"{title}:Q", format=".4f")])
        c.altair_chart(ch.properties(height=260).configure_view(stroke=None), width="stretch")
elif r["kind"] == "ML":
    st.caption("Classical models are fitted in one step, so there are no training curves. Selected settings: "
               + ", ".join(f"{k} = {v}" for k, v in r["params"].items()) + ".")

err = load_json("model_comparison/error_analysis.json")
if err and err.get("known_cases"):
    st.subheader("Difficult photos")
    st.write("Three photos that earlier versions misread, read here by models that never saw their capture group.")
    word = lambda q: q["predicted"] + ("" if q["correct"] else " (wrong)") + (", uncertain" if q["uncertain"] else "")
    st.dataframe(pd.DataFrame([{"Photo": k["image"].replace("_Positive_", "+ ").replace("_Negative_", "- "), "Difficulty": k["problem"],
                                **{n: word(q) for n, q in k["readings"].items()}} for k in err["known_cases"]]), hide_index=True, width="stretch")

m2 = load_json("model_comparison/m2_reproduction.json")
if m2:
    st.subheader("Milestone 2 baseline, checked again")
    st.write(f"Milestone 2 split photos at random. {m2['test_images_whose_slide_is_in_train']} of its {m2['n_test']} test photos "
             "show a capture group that is also in the training set, so its scores were optimistic. The table repeats the M2 recipe "
             "with that split and then with whole capture groups kept apart.")
    st.dataframe(pd.DataFrame([{"Model": x["model"], "Features": "RGB" if x["features"] == "rgb" else "RGB after CLAHE",
                                "M2 random split": x["random_split_accuracy"], "Grouped 5-fold": x["grouped_cv_accuracy"],
                                "Grouped macro F1": x["grouped_cv_macro_f1"]} for x in m2["rows"]]), hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="percent") for c in ("M2 random split", "Grouped 5-fold", "Grouped macro F1")})
