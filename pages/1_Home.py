"""Page 1: Home / Overview Dashboard — Dark Mode Sports Intelligence Command Center."""

import pandas as pd
import streamlit as st

from modules.visualization import (
    load_geojson_data,
    plot_cluster_distribution,
    plot_district_ranking_bar,
    plot_fitness_parameter_means,
    plot_gradient_area_trend,
    plot_health_gauge,
    plot_india_district_choropleth,
    plot_india_state_choropleth,
    plot_state_district_sunburst,
    plot_state_performance_bar,
)
from utils.constants import APP_NAME, APP_TAGLINE, CLUSTER_LABEL_COLORS, FITNESS_SCORE_COLUMNS, PROJECT_ID
from utils.helpers import render_demo_notice_if_needed

df_full = st.session_state["df_active"]
clust = st.session_state.get("clustering_result")
active_full = clust["clustered_df"] if clust is not None else df_full

# Compact Dark Command Header
h_l, h_r = st.columns([2.6, 1.2])
with h_l:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">PROJECT {PROJECT_ID} • AI SPORTS INTELLIGENCE COMMAND CENTER</div>
            <h1 class="hero-title">{APP_NAME}</h1>
            <div class="hero-tagline">"{APP_TAGLINE}"</div>
            <p class="hero-desc">
                Interactive K-Means clustering and talent-density mapping across Indian districts — combining
                youth fitness scores, demographics, and historical state-level sports selection outcomes.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h_r:
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    if st.button("Start Talent Analysis →", type="primary", use_container_width=True):
        st.switch_page("pages/4_AI_Clustering.py")
    if st.button("Open India Talent Map", use_container_width=True):
        st.switch_page("pages/5_India_Map.py")
    if st.button("Upload / Manage CSV", use_container_width=True):
        st.switch_page("pages/2_Data_Management.py")

render_demo_notice_if_needed()

# Interactive Live Filter Bar right on Home
f1, f2, f3 = st.columns([1.2, 1.2, 1.4])
with f1:
    all_states = sorted(active_full["State"].dropna().astype(str).unique().tolist())
    sel_states = st.multiselect("Filter by State(s)", options=all_states, default=[], placeholder="All Indian States")
with f2:
    if "Cluster_Label" in active_full.columns:
        all_clusters = sorted(active_full["Cluster_Label"].dropna().astype(str).unique().tolist())
        sel_clusters = st.multiselect("Filter by Talent Cluster", options=all_clusters, default=[], placeholder="All Clusters")
    else:
        sel_clusters = []
with f3:
    avail_fit = [c for c in FITNESS_SCORE_COLUMNS if c in active_full.columns]
    metric_opts = (["Composite_Fitness_Score"] if "Composite_Fitness_Score" in active_full.columns else []) + avail_fit
    sel_metric = st.selectbox(
        "Focus Fitness Metric",
        options=metric_opts,
        format_func=lambda x: x.replace("_Test_Score", "").replace("_", " "),
    )

active_df = active_full.copy()
if sel_states:
    active_df = active_df[active_df["State"].isin(sel_states)]
if sel_clusters and "Cluster_Label" in active_df.columns:
    active_df = active_df[active_df["Cluster_Label"].isin(sel_clusters)]

if active_df.empty:
    st.warning("No districts match the selected filters.")
    st.stop()

# Compute Live KPIs
n_states = int(active_df["State"].nunique()) if "State" in active_df.columns else 0
n_districts = int(active_df["District"].nunique()) if "District" in active_df.columns else len(active_df)
total_records = int(pd.to_numeric(active_df["Total_Participants"], errors="coerce").sum()) if "Total_Participants" in active_df.columns else len(active_df)
avg_fitness = float(pd.to_numeric(active_df[sel_metric], errors="coerce").mean()) if sel_metric in active_df.columns else 0.0
hist_sel = int(pd.to_numeric(active_df["Historical_Selections"], errors="coerce").sum()) if "Historical_Selections" in active_df.columns else 0
avg_sel_rate = float(pd.to_numeric(active_df["Selection_Rate"], errors="coerce").mean()) if "Selection_Rate" in active_df.columns else 0.0

n_clusters = clust["n_clusters"] if clust is not None else 0
high_pot_count = int((active_df["Cluster_Label"] == "High Talent-Density Potential").sum()) if "Cluster_Label" in active_df.columns else 0

hidden_gems_count = 0
if {"Composite_Fitness_Score", "Selection_Rate"}.issubset(active_df.columns):
    fit_med = active_full["Composite_Fitness_Score"].median()
    sel_med = active_full["Selection_Rate"].median()
    hidden_gems_count = int(((active_df["Composite_Fitness_Score"] >= fit_med) & (active_df["Selection_Rate"] < sel_med)).sum())

# 6-Card AcademyOS-Style Grid (Row 1: Gauge + 2 KPIs, Row 2: 3 KPIs)
r1_c1, r1_c2, r1_c3 = st.columns(3)
with r1_c1:
    status_word = "Strong" if avg_fitness >= 72 else ("Moderate" if avg_fitness >= 60 else "Developing")
    st.markdown(
        f"""
        <div class="dark-card">
            <div class="card-header-row">
                <span class="card-title">National Fitness Readiness</span>
                <span class="card-info-dot">i</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    g_l, g_r = st.columns([1.25, 1.0])
    with g_l:
        st.plotly_chart(plot_health_gauge(avg_fitness, 100.0, height=150), use_container_width=True)
    with g_r:
        st.markdown(
            f"""
            <div style="padding-top: 12px;">
                <div style="color:#34D399; font-weight:700; font-size:1.05rem;">{status_word}</div>
                <div style="color:#94A3B8; font-size:0.82rem; line-height:1.4; margin-top:4px;">
                    Mean {sel_metric.replace('_', ' ')} across {n_districts} filtered districts.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with r1_c2:
    st.markdown(
        f"""
        <div class="dark-card">
            <div class="card-header-row">
                <span class="card-title">Districts &amp; States Analyzed</span>
                <span class="card-info-dot">i</span>
            </div>
            <div class="kpi-body-row">
                <div class="icon-circle">🗺️</div>
                <div>
                    <div class="kpi-num">{n_districts}</div>
                    <div class="kpi-delta">Across {n_states} Indian States / UTs</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with r1_c3:
    st.markdown(
        f"""
        <div class="dark-card">
            <div class="card-header-row">
                <span class="card-title">Total Fitness Assessments</span>
                <span class="card-info-dot">i</span>
            </div>
            <div class="kpi-body-row">
                <div class="icon-circle blue">🏃</div>
                <div>
                    <div class="kpi-num">{total_records:,}</div>
                    <div class="kpi-delta">Youth participant records compiled</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

r2_c1, r2_c2, r2_c3 = st.columns(3)
with r2_c1:
    st.markdown(
        f"""
        <div class="dark-card">
            <div class="card-header-row">
                <span class="card-title">Identified K-Means Clusters</span>
                <span class="card-info-dot">i</span>
            </div>
            <div class="kpi-body-row">
                <div class="icon-circle">🎯</div>
                <div>
                    <div class="kpi-num">{n_clusters}</div>
                    <div class="kpi-delta">{high_pot_count} High Talent-Density districts</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with r2_c2:
    st.markdown(
        f"""
        <div class="dark-card">
            <div class="card-header-row">
                <span class="card-title">Under-Scouted High Potential</span>
                <span class="card-info-dot">i</span>
            </div>
            <div class="kpi-body-row">
                <div class="icon-circle amber">⚡</div>
                <div>
                    <div class="kpi-num">{hidden_gems_count}</div>
                    <div class="kpi-delta warn">High fitness, below-median selections</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with r2_c3:
    st.markdown(
        f"""
        <div class="dark-card">
            <div class="card-header-row">
                <span class="card-title">Historical Selection Records</span>
                <span class="card-info-dot">i</span>
            </div>
            <div class="kpi-body-row">
                <div class="icon-circle">🏅</div>
                <div>
                    <div class="kpi-num">{hist_sel:,}</div>
                    <div class="kpi-delta">Mean selection rate: {avg_sel_rate:.2f}%</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

# Main Interactive Visual Grid
main_l, main_r = st.columns([1.45, 1.0])

with main_l:
    viz_mode = st.radio(
        "Interactive Overview Canvas",
        options=["India Talent Map", "Performance Trajectory", "State Comparison"],
        horizontal=True,
    )
    if viz_mode == "India Talent Map":
        @st.cache_resource(show_spinner=False)
        def _home_geojson():
            return load_geojson_data(allow_network_fetch=True)

        geojson, geo_level, _ = _home_geojson()
        rendered = False
        if geojson is not None and geo_level == "district":
            fig_m = plot_india_district_choropleth(active_df, geojson, view_mode="cluster" if clust else "fitness", height=430)
            if fig_m is not None:
                st.plotly_chart(fig_m, use_container_width=True)
                rendered = True
        if not rendered and geojson is not None and geo_level == "state":
            fig_s = plot_india_state_choropleth(active_df, geojson, view_mode="cluster" if clust else "fitness", height=430)
            if fig_s is not None:
                st.plotly_chart(fig_s, use_container_width=True)
                rendered = True
        if not rendered:
            st.plotly_chart(plot_state_district_sunburst(active_df, height=430), use_container_width=True)
            st.caption("Showing hierarchical State → Cluster → District Explorer (click segments to zoom).")
    elif viz_mode == "Performance Trajectory":
        st.plotly_chart(plot_gradient_area_trend(active_df, metric=sel_metric, height=430), use_container_width=True)
    else:
        st.plotly_chart(plot_state_performance_bar(active_df, metric=sel_metric, height=430), use_container_width=True)

with main_r:
    # Coach-Performance Style Horizontal Progress Bars for Top States
    st.markdown("#### Top Performing States (Benchmark)")
    top_states = (
        active_df.groupby("State", as_index=False)[sel_metric]
        .mean()
        .sort_values(sel_metric, ascending=False)
        .head(5)
    )
    bars_html = '<div class="dark-card">'
    for _, sr in top_states.iterrows():
        val = float(sr[sel_metric])
        pct = max(5.0, min(100.0, val))
        bars_html += f"""
        <div class="prog-row">
            <div class="prog-label-line">
                <span><strong>{sr['State']}</strong></span>
                <span style="color:#34D399; font-weight:700;">{val:.1f}</span>
            </div>
            <div class="prog-track">
                <div class="prog-fill" style="width:{pct:.1f}%;"></div>
            </div>
        </div>
        """
    bars_html += "</div>"
    st.markdown(bars_html, unsafe_allow_html=True)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    if clust is not None:
        st.plotly_chart(plot_cluster_distribution(clust["summary_df"], chart_type="pie", height=300), use_container_width=True)

# Bottom 3-Column Executive Strip (Top Districts | Scouting Alerts | Fitness Parameters)
b1, b2, b3 = st.columns([1.05, 1.1, 1.05])

with b1:
    st.markdown("#### Top Districts Snapshot")
    top_d = active_df.sort_values(sel_metric, ascending=False).head(5)
    d_html = '<div class="dark-card">'
    for _, dr in top_d.iterrows():
        dval = float(dr[sel_metric])
        dpct = max(5.0, min(100.0, dval))
        lbl = str(dr.get("Cluster_Label", ""))
        dot_col = CLUSTER_LABEL_COLORS.get(lbl, "#10B981")
        d_html += f"""
        <div class="prog-row">
            <div class="prog-label-line">
                <span><span style="color:{dot_col};">●</span> <strong>{dr['District']}</strong> <span style="color:#94A3B8; font-size:0.76rem;">({dr['State']})</span></span>
                <span style="color:#F8FAFC; font-weight:700;">{dval:.1f}</span>
            </div>
            <div class="prog-track">
                <div class="prog-fill" style="width:{dpct:.1f}%; background:{dot_col};"></div>
            </div>
        </div>
        """
    d_html += "</div>"
    st.markdown(d_html, unsafe_allow_html=True)

with b2:
    st.markdown("#### Scouting Exceptions & Alerts")
    alerts_html = '<div class="dark-card">'
    if {"Composite_Fitness_Score", "Selection_Rate"}.issubset(active_df.columns):
        fit_med = active_full["Composite_Fitness_Score"].median()
        sel_med = active_full["Selection_Rate"].median()
        gems = active_df[(active_df["Composite_Fitness_Score"] >= fit_med) & (active_df["Selection_Rate"] < sel_med)].sort_values("Composite_Fitness_Score", ascending=False)
        if not gems.empty:
            top_gem = gems.iloc[0]
            alerts_html += f"""
            <div class="alert-row amber">
                <div>⚡</div>
                <div>
                    <div class="alert-title">Under-Scouted Potential: {top_gem['District']} ({top_gem['State']})</div>
                    <div class="alert-sub">Fitness {top_gem['Composite_Fitness_Score']:.1f} vs. Selection Rate {top_gem['Selection_Rate']:.2f}% ({len(gems)} similar districts)</div>
                </div>
            </div>
            """
    if "Cluster_Label" in active_df.columns:
        dev = active_df[active_df["Cluster_Label"] == "Development Priority"]
        if not dev.empty:
            low_d = dev.sort_values("Composite_Fitness_Score").iloc[0]
            alerts_html += f"""
            <div class="alert-row red">
                <div>🔻</div>
                <div>
                    <div class="alert-title">Development Priority: {len(dev)} District(s)</div>
                    <div class="alert-sub">Lowest aggregate score in {low_d['District']} ({low_d['State']}): {low_d['Composite_Fitness_Score']:.1f}</div>
                </div>
            </div>
            """
    if clust is not None:
        alerts_html += f"""
        <div class="alert-row green">
            <div>✅</div>
            <div>
                <div class="alert-title">K-Means Segmentation Verified</div>
                <div class="alert-sub">Silhouette = {clust['silhouette_score']:.3f} across k = {clust['n_clusters']} clusters</div>
            </div>
        </div>
        """
    alerts_html += "</div>"
    st.markdown(alerts_html, unsafe_allow_html=True)

with b3:
    st.markdown("#### Fitness Parameter Profile")
    if avail_fit:
        st.plotly_chart(plot_fitness_parameter_means(active_df, avail_fit, height=280), use_container_width=True)

st.markdown("---")
# Analytical Workflow & How Our AI Works
with st.expander("End-to-End Analytical Workflow & How Our AI Works", expanded=False):
    steps = [
        ("1", "Data Collection", "District fitness & demographic CSV"),
        ("2", "Data Cleaning", "Missing, type & duplicate audit"),
        ("3", "Feature Selection", "6 fitness + demographic metrics"),
        ("4", "Standardization", "Z-score scaling via StandardScaler"),
        ("5", "K-Means Model", "Elbow & Silhouette guided clustering"),
        ("6", "Interpretation", "Centroid-based potential labels"),
        ("7", "Validation", "Historical selection correlation"),
        ("8", "District Insights", "Benchmarking & PDF reporting"),
    ]
    wf_cols = st.columns(8)
    for col, (num, title, desc) in zip(wf_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="workflow-step">
                    <div class="workflow-num">{num}</div>
                    <div class="workflow-title">{title}</div>
                    <div class="workflow-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.markdown("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### What is K-Means & Why Unsupervised?")
        st.write(
            "Predefined district 'talent-density' labels rarely exist. K-Means segments districts by "
            "multi-dimensional fitness similarity without needing prior labels."
        )
    with c2:
        st.markdown("##### StandardScaler, Elbow & Silhouette")
        st.write(
            "StandardScaler normalizes features to mean 0 and variance 1. Elbow inertia and Silhouette score "
            "help identify optimal cluster count *k*."
        )
    with c3:
        st.markdown("##### PCA & Responsible Framing")
        st.write(
            "PCA projects districts into 2D for visual inspection. Cluster labels indicate district-level "
            "fitness potential—not guaranteed athletic talent."
        )
