"""Page 3: Fitness Data Explorer — Interactive Charts & Multi-Dimensional Filtering."""

import pandas as pd
import streamlit as st

from modules.visualization import (
    plot_age_distribution,
    plot_correlation_heatmap,
    plot_district_ranking_bar,
    plot_fitness_parameter_means,
    plot_gender_distribution,
    plot_parameter_boxplot,
    plot_parameter_histogram,
    plot_state_performance_bar,
)
from utils.constants import FITNESS_SCORE_COLUMNS
from utils.helpers import render_demo_notice_if_needed

st.title("Fitness Data Explorer")
st.caption("Interactively explore district-level fitness scores, demographic participation, distributions, and feature correlations.")

render_demo_notice_if_needed()

df = st.session_state["df_active"].copy()
avail_fitness = [c for c in FITNESS_SCORE_COLUMNS if c in df.columns]
if "Composite_Fitness_Score" in df.columns:
    param_options = ["Composite_Fitness_Score"] + avail_fitness
else:
    param_options = avail_fitness

if not param_options:
    st.error("No fitness-test score columns found in the active dataset. Please upload a valid dataset in Data Management.")
    st.stop()

# Interactive Filter Bar
st.markdown("### Interactive Filters")
fc1, fc2, fc3, fc4 = st.columns(4)

with fc1:
    all_states = sorted(df["State"].dropna().astype(str).unique().tolist())
    sel_states = st.multiselect("Filter State(s)", options=all_states, default=[])

filtered = df[df["State"].isin(sel_states)] if sel_states else df.copy()

with fc2:
    avail_districts = sorted(filtered["District"].dropna().astype(str).unique().tolist())
    sel_districts = st.multiselect("Filter District(s)", options=avail_districts, default=[])

if sel_districts:
    filtered = filtered[filtered["District"].isin(sel_districts)]

with fc3:
    sel_param = st.selectbox(
        "Primary Fitness Parameter",
        options=param_options,
        format_func=lambda c: c.replace("_Test_Score", "").replace("_", " "),
    )

with fc4:
    gender_options = ["All Participants"]
    if {"Male_Participants", "Female_Participants"}.issubset(df.columns):
        gender_options += ["Female-Majority / High Female Share (>=40%)", "Male-Majority (<40% Female Share)"]
    sel_gender = st.selectbox("Gender Participation Cohort", options=gender_options)

if sel_gender != "All Participants" and {"Female_Participants", "Total_Participants"}.issubset(filtered.columns):
    tot = pd.to_numeric(filtered["Total_Participants"], errors="coerce")
    fem = pd.to_numeric(filtered["Female_Participants"], errors="coerce")
    ratio = fem / tot.replace(0, pd.NA)
    if sel_gender.startswith("Female-Majority"):
        filtered = filtered[ratio >= 0.40]
    else:
        filtered = filtered[ratio < 0.40]

# Age Group Filter if Average_Age exists
if "Average_Age" in filtered.columns and filtered["Average_Age"].notna().any():
    age_series = pd.to_numeric(filtered["Average_Age"], errors="coerce").dropna()
    min_a, max_a = float(age_series.min()), float(age_series.max())
    if max_a > min_a:
        age_range = st.slider(
            "Filter by District Average Age Range (Years)",
            min_value=round(min_a, 1),
            max_value=round(max_a, 1),
            value=(round(min_a, 1), round(max_a, 1)),
            step=0.1,
        )
        filtered = filtered[
            (pd.to_numeric(filtered["Average_Age"], errors="coerce") >= age_range[0])
            & (pd.to_numeric(filtered["Average_Age"], errors="coerce") <= age_range[1])
        ]

if filtered.empty:
    st.warning("No districts match the selected filter criteria. Adjust your filters above.")
    st.stop()

# Filtered KPI Strip
k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Districts", len(filtered))
k2.metric("States Represented", int(filtered["State"].nunique()))
k3.metric(f"Mean {sel_param.replace('_', ' ')}", f"{pd.to_numeric(filtered[sel_param], errors='coerce').mean():.2f}")
if "Total_Participants" in filtered.columns:
    k4.metric("Total Participants", f"{int(pd.to_numeric(filtered['Total_Participants'], errors='coerce').sum()):,}")
else:
    k4.metric("Max Score", f"{pd.to_numeric(filtered[sel_param], errors='coerce').max():.2f}")

st.divider()

# Row 1: District & State Comparisons (with interactive click-to-inspect!)
r1_l, r1_r = st.columns(2)
with r1_l:
    top_n = st.slider("Number of districts in ranking chart", 5, min(30, max(5, len(filtered))), min(15, len(filtered)))
    rank_fig = plot_district_ranking_bar(filtered, metric=sel_param, top_n=top_n, height=440)
    rank_ev = st.plotly_chart(rank_fig, use_container_width=True, on_select="rerun", key="explorer_rank_click")
with r1_r:
    st.plotly_chart(plot_state_performance_bar(filtered, metric=sel_param, height=440), use_container_width=True)

sel_obj = getattr(rank_ev, "selection", None) if rank_ev is not None else None
sel_pts = sel_obj.get("points", []) if isinstance(sel_obj, dict) else getattr(sel_obj, "points", []) if sel_obj is not None else []
cd_vals = sel_pts[0].get("customdata") if sel_pts and isinstance(sel_pts[0], dict) else None
if cd_vals and len(cd_vals) >= 2:
    cd_dist, cd_st = cd_vals[0], cd_vals[1]
    hit_row = filtered[(filtered["District"] == cd_dist) & (filtered["State"] == cd_st)]
    if not hit_row.empty:
        hr = hit_row.iloc[0]
        c_info, c_btn = st.columns([3.0, 1.0])
        with c_info:
            st.markdown(
                f"""
                <div class="dark-card" style="border-left: 4px solid #10B981;">
                    <span style="color:#34D399; font-weight:700;">SELECTED DISTRICT:</span>
                    <strong style="color:#FFFFFF;">{cd_dist} ({cd_st})</strong> —
                    {sel_param.replace('_', ' ')}: <b>{hr[sel_param]}</b> •
                    Composite Fitness: <b>{hr.get('Composite_Fitness_Score', 'N/A')}</b> •
                    Selections: <b>{hr.get('Historical_Selections', 'N/A')}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_btn:
            if st.button(f"Inspect {cd_dist} →", type="primary", use_container_width=True):
                st.session_state["selected_insight_state"] = cd_st
                st.session_state["selected_insight_district"] = cd_dist
                st.switch_page("pages/7_District_Insights.py")

# Row 2: Gender & Age Distributions
r2_l, r2_r = st.columns(2)
with r2_l:
    if {"Male_Participants", "Female_Participants"}.issubset(filtered.columns):
        st.plotly_chart(plot_gender_distribution(filtered, height=400), use_container_width=True)
    else:
        st.info("Gender participation columns (`Male_Participants`, `Female_Participants`) are not in this dataset.")
with r2_r:
    if "Average_Age" in filtered.columns and filtered["Average_Age"].notna().any():
        st.plotly_chart(plot_age_distribution(filtered, height=400), use_container_width=True)
    else:
        st.info("`Average_Age` column is not available in this dataset.")

# Row 3: 6-Parameter Comparison & Histogram
r3_l, r3_r = st.columns(2)
with r3_l:
    if avail_fitness:
        st.plotly_chart(plot_fitness_parameter_means(filtered, avail_fitness, height=400), use_container_width=True)
with r3_r:
    st.plotly_chart(plot_parameter_histogram(filtered, sel_param, height=400), use_container_width=True)

# Row 4: Box Plots & Correlation Heatmap
r4_l, r4_r = st.columns(2)
with r4_l:
    if avail_fitness:
        st.plotly_chart(plot_parameter_boxplot(filtered, avail_fitness, height=450), use_container_width=True)
with r4_r:
    corr_candidates = [c for c in (avail_fitness + ["Average_Age", "BMI_Average", "Historical_Selections", "Selection_Rate"]) if c in filtered.columns]
    if len(corr_candidates) >= 2:
        st.plotly_chart(plot_correlation_heatmap(filtered, corr_candidates, height=450), use_container_width=True)

# Row 5: Full District Ranking Table for Selected Parameter
st.markdown(f"### District Ranking Table by {sel_param.replace('_', ' ')}")
rank_cols = [c for c in ["District", "State", sel_param, "Composite_Fitness_Score", "Total_Participants", "Historical_Selections"] if c in filtered.columns]
rank_cols = list(dict.fromkeys(rank_cols))
ranked_tbl = filtered[rank_cols].sort_values(sel_param, ascending=False).reset_index(drop=True)
ranked_tbl.index = ranked_tbl.index + 1
ranked_tbl.index.name = "Rank"
st.dataframe(ranked_tbl, use_container_width=True, height=340)
