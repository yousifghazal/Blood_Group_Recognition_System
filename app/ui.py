"""Shared look and helpers. Colours come from the Milestone 1 and 2 slides."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import CLASSES, DISCLAIMER, DISPLAY  # noqa: E402

INK, SLATE, MUTED, LINE, PANEL = "#0F172A", "#334155", "#475569", "#CBD5E1", "#F8FAFC"
ROSE, TEAL = "#E11D48", "#0D9488"
ASSETS, SAMPLES = ROOT / "app" / "assets", ROOT / "app" / "samples"
ORDER = [DISPLAY[c] for c in CLASSES]

CSS = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;600&display=swap');
h1,h2,h3{{font-family:'Space Grotesk','Segoe UI',sans-serif!important;letter-spacing:-.01em;color:{INK}}}
h1{{font-size:2.5rem!important;line-height:1.12!important}}
.block-container{{max-width:1120px;padding-top:3.2rem}}
.note{{border:1px solid #FECDD3;background:#FFF1F2;color:#881337;border-radius:6px;padding:.65rem .9rem;font-size:.92rem;margin:.4rem 0 1rem}}
.group{{font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:5.5rem;line-height:1;color:{INK}}}
.facts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1.2rem;border-top:1px solid {LINE};border-bottom:1px solid {LINE};padding:1.1rem 0;margin:1rem 0 1.6rem}}
.facts b{{display:block;font-family:'Space Grotesk',sans-serif;font-size:1.9rem;color:{INK};line-height:1.15}}
.facts span{{color:{MUTED};font-size:.92rem}}
.state{{font-weight:600}} .clumped{{color:{ROSE}}} .smooth{{color:{TEAL}}}
.sub{{color:{MUTED};font-size:1.08rem;max-width:62ch}}
</style>"""


def page(title: str, intro: str = "", disclaimer: bool = False):
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(title)
    if intro:
        st.markdown(f"<p class='sub'>{intro}</p>", unsafe_allow_html=True)
    if disclaimer:
        st.markdown(f"<div class='note' role='note'>{DISCLAIMER}</div>", unsafe_allow_html=True)


def facts(items):
    st.markdown("<div class='facts'>" + "".join(f"<div><b>{v}</b><span>{k}</span></div>" for v, k in items)
                + "</div>", unsafe_allow_html=True)


def missing(what: str, cmd: str):
    st.info(f"{what} not available yet. Run `{cmd}` from the project folder, then reload this page.")


def bars(df: pd.DataFrame, x: str, y: str, colour: str | None = None, palette=None, sort=None, fmt="d",
         height=280, domain=None):
    """Bar chart with direct labels and tooltips; grouped when `colour` is given."""
    scale = alt.Scale(domain=domain) if domain else alt.Undefined
    enc = dict(x=alt.X(f"{x}:N", sort=sort, title=None, axis=alt.Axis(labelAngle=0, ticks=False, domainColor=LINE)),
               y=alt.Y(f"{y}:Q", title=None, scale=scale, axis=alt.Axis(gridColor="#E2E8F0", domain=False, ticks=False, format=fmt)),
               tooltip=[alt.Tooltip(c, format=fmt) if c == y else c for c in df.columns])
    if colour:
        names = list(dict.fromkeys(df[colour]))
        enc["xOffset"] = alt.XOffset(f"{colour}:N", sort=names)
        enc["color"] = alt.Color(f"{colour}:N", sort=names, scale=alt.Scale(domain=names, range=palette or [ROSE, TEAL]),
                                 legend=alt.Legend(title=None, orient="top", labelLimit=400))
    base = alt.Chart(df).encode(**enc)
    mark = base.mark_bar(cornerRadiusEnd=4, **({} if colour else {"color": TEAL, "size": 34}))
    text = base.mark_text(dy=-7, fontSize=12, color=SLATE).encode(text=alt.Text(f"{y}:Q", format=fmt), color=alt.value(SLATE))
    st.altair_chart((mark + text).properties(height=height).configure_view(stroke=None), width="stretch")


def confusion(matrix, height=380):
    df = pd.DataFrame([dict(Actual=ORDER[i], Predicted=ORDER[j], Images=v)
                       for i, r in enumerate(matrix) for j, v in enumerate(r)])
    top = max(1, df.Images.max())
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=ORDER, axis=alt.Axis(orient="top", labelAngle=0, ticks=False, domain=False)),
        y=alt.Y("Actual:N", sort=ORDER, axis=alt.Axis(ticks=False, domain=False)), tooltip=["Actual", "Predicted", "Images"])
    rect = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("Images:Q", scale=alt.Scale(range=["#F1F5F9", "#0F766E"], domain=[0, top]), legend=None))
    text = base.mark_text(fontSize=13).encode(text="Images:Q", color=alt.condition(alt.datum.Images > top / 2, alt.value("white"), alt.value(INK)))
    st.altair_chart((rect + text).properties(height=height).configure_view(stroke=None), width="stretch")
