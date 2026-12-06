"""SPORTSCOPE AI – Main Streamlit Application Entrypoint."""

import streamlit as st

from utils.constants import APP_TITLE, LOGO_PATH
from utils.helpers import init_session_state, load_custom_css, render_sidebar_branding

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🏅",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_css()
init_session_state()

if LOGO_PATH.exists():
    st.logo(str(LOGO_PATH), size="large")

pages = [
    st.Page("pages/1_Home.py", title="Home Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Data_Management.py", title="Data Management", icon=":material/database:"),
    st.Page("pages/3_Fitness_Explorer.py", title="Fitness Data Explorer", icon=":material/analytics:"),
    st.Page("pages/4_AI_Clustering.py", title="AI Talent Clustering", icon=":material/hub:"),
    st.Page("pages/5_India_Map.py", title="India Talent-Density Map", icon=":material/map:"),
    st.Page("pages/6_Historical_Validation.py", title="Historical Validation", icon=":material/verified:"),
    st.Page("pages/7_District_Insights.py", title="District Insights", icon=":material/location_city:"),
    st.Page("pages/8_Report_Generation.py", title="Report Generation", icon=":material/summarize:"),
]

pg = st.navigation(pages)
render_sidebar_branding()
pg.run()
