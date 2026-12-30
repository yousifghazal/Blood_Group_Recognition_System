"""Entry point: streamlit run app/app.py"""
import ui  # noqa: F401  (puts the project root on sys.path)
import streamlit as st

st.set_page_config(page_title="Automated Blood Group Recognition System", page_icon=":material/bloodtype:", layout="wide")
st.navigation([
    st.Page("pages/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("pages/recognition.py", title="Blood group recognition", icon=":material/bloodtype:"),
    st.Page("pages/performance.py", title="Model performance", icon=":material/monitoring:"),
    st.Page("pages/dataset.py", title="Dataset explorer", icon=":material/dataset:"),
    st.Page("pages/documentation.py", title="Project documentation", icon=":material/description:"),
    st.Page("pages/about.py", title="About the project", icon=":material/groups:"),
]).run()
