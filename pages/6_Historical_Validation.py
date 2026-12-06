"""Page 6: Historical Validation — Comparing Clusters Against Historical Selection Outcomes."""

import pandas as pd
import plotly.express as px
import streamlit as st

from modules.clustering import run_kmeans_pipeline
from modules.data_processing import get_numeric_ml_candidates
from modules.validation import check_historical_columns, compute_historical_validation
from modules.visualization import (
    plot_cluster_selection_comparison,
    plot_fitness_vs_selection_scatter,
)
from utils.constants import FITNESS_SCORE_COLUMNS
from utils.helpers import render_demo_notice_if_needed

st.title("Historical Sports Selection Validation")
st.caption(
    "Evaluate how unsupervised K-Means fitness clusters align with historical state-level sports selection outcomes."
)

render_demo_notice_if_needed()

df = st.session_state["df_active"].copy()
clust = st.session_state.get("clustering_result")

# Ensure historical columns exist or allow user to upload/merge them
hist_status = check_historical_columns(df)
if not hist_status["is_available"]:
    st.warning(
        "Historical selection data (`Historical_Selections` or `Selection_Rate`) is NOT present in the active dataset. "
        "SPORTSCOPE AI never fabricates validation metrics. Upload a historical selection CSV below to merge by State & District."
    )
    hist_up = st.file_uploader(
        "Upload Historical Selection CSV (must contain State, District, and Historical_Selections or Selection_Rate)",
        type=["csv"],
    )
    if hist_up is not None:
        try:
            hdf = pd.read_csv(hist_up)
            req_merge = {"State", "District"}
            if not req_merge.issubset(hdf.columns):
                st.error("Uploaded file must include 'State' and 'District' columns.")
            else:
                cols_to_merge = ["State", "District"] + [
                    c for c in ["Historical_Selections", "Selection_Rate", "Reference_Category"] if c in hdf.columns
                ]
                merged = df.merge(hdf[cols_to_merge].drop_duplicates(["State", "District"]), on=["State", "District"], how="left")
                st.session_state["df_active"] = merged
                st.session_state["clustering_result"] = None
                st.success("Merged historical selection data! Please run K-Means clustering or validate below.")
                st.rerun()
        except Exception as exc:
            st.error(f"Failed to merge historical CSV: {exc}")
    st.stop()

# Ensure clustering is available
if clust is None:
    st.info("K-Means clustering has not been run yet on the current dataset.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Quick Run K-Means (k=4) for Validation", type="primary", use_container_width=True):
            feats = [c for c in FITNESS_SCORE_COLUMNS if c in df.columns] or get_numeric_ml_candidates(df)[:6]
            clust = run_kmeans_pipeline(df, feats, n_clusters=4, random_state=42)
            st.session_state["clustering_result"] = clust
            st.rerun()
    with c2:
        if st.button("Open Full AI Clustering Page", use_container_width=True):
            st.switch_page("pages/4_AI_Clustering.py")
    st.stop()

val_res = compute_historical_validation(clust["clustered_df"])
st.session_state["validation_result"] = val_res

if not val_res["available"]:
    st.error(val_res["reason"])
    st.stop()

if val_res.get("derived_rate_note"):
    st.info(val_res["derived_rate_note"])

target_col = val_res["target_col"]
corr_df = val_res["corr_df"]
cluster_val_df = val_res["cluster_val_df"]
state_val_df = val_res["state_val_df"]
under_df = val_res["under_represented_df"]

# Summary KPIs
k1, k2, k3, k4 = st.columns(4)
if not corr_df.empty:
    comp_row = corr_df[corr_df["Fitness_Indicator"] == "Composite Fitness Score"]
    r_val = float(comp_row["Pearson_r"].iloc[0]) if not comp_row.empty else float(corr_df["Pearson_r"].iloc[0])
    rho_val = float(comp_row["Spearman_rho"].iloc[0]) if not comp_row.empty else float(corr_df["Spearman_rho"].iloc[0])
else:
    r_val, rho_val = 0.0, 0.0

k1.metric("Pearson r (Fitness vs Selection)", f"{r_val:.3f}")
k2.metric("Spearman rho (Rank Corr.)", f"{rho_val:.3f}")
k3.metric("Total Historical Selections", f"{int(pd.to_numeric(clust['clustered_df'].get('Historical_Selections', 0), errors='coerce').sum()):,}")
k4.metric("Under-Represented High-Potential Districts", len(under_df))

st.divider()

# Charts Row 1: Fitness vs Selection Scatter & Cluster-wise Selection Rates
c_l, c_r = st.columns(2)
with c_l:
    st.plotly_chart(
        plot_fitness_vs_selection_scatter(clust["clustered_df"], target_col=target_col, height=430),
        use_container_width=True,
    )
with c_r:
    if not cluster_val_df.empty:
        st.plotly_chart(plot_cluster_selection_comparison(cluster_val_df, height=430), use_container_width=True)

# Cluster-Wise Selection Table & Correlation Table
t_l, t_r = st.columns([1.25, 1.0])
with t_l:
    st.markdown("#### Cluster-Wise Historical Selection Concentration")
    st.dataframe(cluster_val_df, use_container_width=True, hide_index=True)
with t_r:
    st.markdown("#### Correlation: Fitness Indicators vs. Selection Outcomes")
    st.dataframe(corr_df, use_container_width=True, hide_index=True)

# State-Wise Selection Performance
st.markdown("#### State-Wise Historical Selection Performance")
s_l, s_r = st.columns([1.3, 1.0])
with s_l:
    y_state = "Total_Selections" if "Total_Selections" in state_val_df.columns else "Mean_Selection_Rate_Pct"
    st_fig = px.bar(
        state_val_df.sort_values(y_state, ascending=False).head(15),
        x="State",
        y=y_state,
        color="Mean_Fitness_Score" if "Mean_Fitness_Score" in state_val_df.columns else None,
        color_continuous_scale=["#1E3A5F", "#3B82F6", "#10B981"],
        title=f"Top 15 States by {y_state.replace('_', ' ')}",
    )
    st_fig.update_xaxes(tickangle=-35, showgrid=True, gridcolor="#182742")
    st_fig.update_yaxes(showgrid=True, gridcolor="#182742")
    st_fig.update_layout(
        template="plotly_dark",
        height=400,
        paper_bgcolor="#0F1A2E",
        plot_bgcolor="#0B1324",
        font=dict(color="#CBD5E1"),
    )
    st.plotly_chart(st_fig, use_container_width=True)
with s_r:
    st.dataframe(state_val_df.sort_values(y_state, ascending=False), use_container_width=True, hide_index=True, height=400)

# High-Potential / Limited Historical Selection Districts
st.markdown("#### Priority Scouting Candidates: Strong Fitness Potential with Lower Historical Selections")
if not under_df.empty:
    st.dataframe(under_df, use_container_width=True, hide_index=True)
else:
    st.info("No districts matched the above-median fitness / below-median selection criterion.")

# Optional Reference Label Consistency (only if real categorical reference exists)
if val_res.get("reference_metrics") is not None:
    ref = val_res["reference_metrics"]
    st.markdown(f"#### Reference Category Alignment (`{ref['reference_column']}` vs. K-Means Cluster)")
    st.dataframe(ref["crosstab"], use_container_width=True)

# Explicit Methodological Limitations
st.markdown("### Methodological Limitations & Responsible Interpretation")
for lim in val_res["limitations"]:
    st.markdown(f'<div class="insight-item warning">{lim}</div>', unsafe_allow_html=True)
