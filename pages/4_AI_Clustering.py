"""Page 4: AI Talent Clustering — Interactive K-Means ML Pipeline & 4-Panel Diagnostics."""

import pandas as pd
import streamlit as st

from modules.clustering import evaluate_k_range, run_kmeans_pipeline
from modules.data_processing import get_numeric_ml_candidates
from modules.database import list_clustering_runs, save_clustering_run
from modules.visualization import (
    plot_cluster_distribution,
    plot_cluster_radar,
    plot_district_ranking_bar,
    plot_elbow_curve,
    plot_intercluster_distance_map,
    plot_pca_scatter,
    plot_silhouette_curve,
    plot_silhouette_samples_chart,
    plot_state_cluster_stacked,
)
from utils.constants import CLUSTER_LABEL_COLORS, FITNESS_SCORE_COLUMNS
from utils.helpers import render_demo_notice_if_needed

st.title("AI Talent-Density Clustering (K-Means)")
st.caption(
    "Configure features, evaluate optimal clusters with Elbow & Silhouette diagnostics, "
    "train Scikit-learn K-Means, and click any point to inspect districts."
)

render_demo_notice_if_needed()

df = st.session_state["df_active"].copy()
candidates = get_numeric_ml_candidates(df)
default_features = [c for c in FITNESS_SCORE_COLUMNS if c in candidates] or candidates[:6]

if not candidates:
    st.error("No numeric features suitable for clustering were found in the active dataset.")
    st.stop()

# Interactive Configuration Panel
with st.container():
    cfg_l, cfg_r = st.columns([1.9, 1.3])
    with cfg_l:
        selected_features = st.multiselect(
            "Select Numerical Fitness & Demographic Features",
            options=candidates,
            default=default_features,
            help="Features are standardized with StandardScaler (mean=0, std=1) before K-Means clustering.",
        )
        if selected_features:
            complete_rows = int(df[selected_features].apply(pd.to_numeric, errors="coerce").notna().all(axis=1).sum())
            incomplete_rows = len(df) - complete_rows
            if incomplete_rows > 0:
                st.warning(
                    f"{incomplete_rows} district row(s) have missing values in selected features and will be excluded "
                    "(never silently imputed)."
                )
    with cfg_r:
        k_max_eval = st.slider("Max k to evaluate", min_value=4, max_value=10, value=8)
        eval_btn = st.button("Re-Evaluate Optimal k (Elbow & Silhouette)", use_container_width=True)

if (eval_btn or st.session_state.get("eval_result") is None) and selected_features:
    try:
        st.session_state["eval_result"] = evaluate_k_range(df, selected_features, k_min=2, k_max=k_max_eval)
    except Exception as exc:
        st.error(f"Evaluation failed: {exc}")

eval_res = st.session_state.get("eval_result")
rec_k = eval_res["recommended_k"] if eval_res else 4

# Train Controls
run_c1, run_c2, run_c3 = st.columns([1.1, 1.2, 1.3])
with run_c1:
    use_rec = st.checkbox(f"Use Recommended k ({rec_k})", value=False)
with run_c2:
    chosen_k = rec_k if use_rec else st.slider("Clusters (k)", min_value=2, max_value=8, value=4)
with run_c3:
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    run_clicked = st.button("Run K-Means Analysis", type="primary", use_container_width=True)

if run_clicked:
    try:
        with st.spinner("Scaling features, fitting K-Means++, computing MDS & Silhouette diagnostics..."):
            res = run_kmeans_pipeline(df, selected_features, n_clusters=int(chosen_k), random_state=42)
            st.session_state["clustering_result"] = res
            st.session_state["validation_result"] = None
            save_clustering_run(
                dataset_name=st.session_state.get("dataset_name", "unknown"),
                is_demo=st.session_state.get("is_demo_data", True),
                n_clusters=res["n_clusters"],
                recommended_k=rec_k,
                silhouette=res["silhouette_score"],
                inertia=res["inertia"],
                features=res["feature_cols"],
                summary=res["summary_df"].to_dict(orient="records"),
            )
        st.success(f"K-Means trained (k={res['n_clusters']}, Silhouette={res['silhouette_score']:.4f}).")
    except Exception as exc:
        st.error(f"K-Means failed: {exc}")

res = st.session_state.get("clustering_result")
if res is None:
    st.info("Select features and click **Run K-Means Analysis** to train the clustering model.")
    st.stop()

# KPI Strip
mk1, mk2, mk3, mk4, mk5 = st.columns(5)
mk1.metric("Clusters (k)", res["n_clusters"])
mk2.metric("Districts Clustered", len(res["clustered_df"]))
mk3.metric("Mean Silhouette", f"{res['silhouette_score']:.4f}")
mk4.metric("Inertia (WCSS)", f"{res['inertia']:.1f}")
mk5.metric("Recommended k", rec_k)

# 4-Panel ML Diagnostics Grid (Inspired by Image 3)
st.markdown("### 4-Panel K-Means Diagnostics Grid")
st.caption("Click any district point in the PCA Cluster Scatter to inspect its profile immediately below.")

diag_r1_l, diag_r1_r = st.columns(2)
with diag_r1_l:
    pca_fig = plot_pca_scatter(res["clustered_df"], res["pca_explained_variance"], res["color_map"], height=430)
    pca_event = st.plotly_chart(pca_fig, use_container_width=True, on_select="rerun", key="pca_scatter_select")
with diag_r1_r:
    if eval_res is not None:
        st.plotly_chart(plot_elbow_curve(eval_res["metrics_df"], eval_res["elbow_k"], height=430), use_container_width=True, key="elbow_curve_chart")

diag_r2_l, diag_r2_r = st.columns(2)
with diag_r2_l:
    if "Sample_Silhouette" in res["clustered_df"].columns:
        st.plotly_chart(
            plot_silhouette_samples_chart(res["clustered_df"], res["silhouette_score"], res["color_map"], height=430),
            use_container_width=True,
            key="sil_samples_chart",
        )
with diag_r2_r:
    if "intercluster_df" in res:
        st.plotly_chart(
            plot_intercluster_distance_map(res["intercluster_df"], res["color_map"], height=430),
            use_container_width=True,
            key="mds_intercluster_chart",
        )

# Interactive Click-to-Inspect Handler from PCA Scatter
sel_obj = getattr(pca_event, "selection", None) if pca_event is not None else None
sel_points = sel_obj.get("points", []) if isinstance(sel_obj, dict) else getattr(sel_obj, "points", []) if sel_obj is not None else []
cd_vals = sel_points[0].get("customdata") if sel_points and isinstance(sel_points[0], dict) else None
if cd_vals and len(cd_vals) >= 2:
    d_name, s_name = cd_vals[0], cd_vals[1]
    hit = res["clustered_df"][(res["clustered_df"]["District"] == d_name) & (res["clustered_df"]["State"] == s_name)]
    if not hit.empty:
        hr = hit.iloc[0]
        lbl = hr["Cluster_Label"]
        col_hex = CLUSTER_LABEL_COLORS.get(lbl, "#10B981")
        st.markdown(
            f"""
            <div class="dark-card" style="border-left: 5px solid {col_hex}; margin-bottom: 1rem;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                    <div>
                        <div style="font-size:0.78rem; color:#94A3B8; font-weight:700;">SELECTED FROM PCA SCATTER • {s_name.upper()}</div>
                        <div style="font-size:1.25rem; font-weight:800; color:#FFFFFF;">{d_name}</div>
                        <div style="font-size:0.86rem; color:#CBD5E1; margin-top:4px;">
                            Composite Fitness: <b>{hr.get('Composite_Fitness_Score', 'N/A')}</b> •
                            Sample Silhouette: <b>{hr.get('Sample_Silhouette', 'N/A')}</b> •
                            Historical Selections: <b>{hr.get('Historical_Selections', 'N/A')}</b>
                        </div>
                    </div>
                    <span class="cluster-badge" style="background:{col_hex};">{lbl}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Secondary Analytical Tabs
tab_prof, tab_sil_k, tab_centroids, tab_table = st.tabs(
    ["Cluster Profiles & Radar", "Silhouette Score vs k", "Centroid Matrices", "District Assignments & Export"]
)

with tab_prof:
    for ins in res["insights"]:
        st.markdown(f'<div class="insight-item positive">{ins}</div>', unsafe_allow_html=True)

    p_l, p_r = st.columns(2)
    with p_l:
        st.plotly_chart(plot_cluster_radar(res["centroids_orig"], res["feature_cols"], res["color_map"], height=440), use_container_width=True)
    with p_r:
        st.plotly_chart(plot_state_cluster_stacked(res["clustered_df"], res["color_map"], height=440), use_container_width=True)

    c_l, c_r = st.columns([1.0, 1.35])
    with c_l:
        st.plotly_chart(plot_cluster_distribution(res["summary_df"], chart_type="pie", height=400), use_container_width=True)
    with c_r:
        if "Composite_Fitness_Score" in res["clustered_df"].columns:
            sel_cl = st.selectbox("Filter Cluster for District Comparison", ["All Clusters"] + res["summary_df"]["Cluster_Label"].tolist())
            sub_cdf = res["clustered_df"] if sel_cl == "All Clusters" else res["clustered_df"][res["clustered_df"]["Cluster_Label"] == sel_cl]
            st.plotly_chart(plot_district_ranking_bar(sub_cdf, metric="Composite_Fitness_Score", top_n=min(15, len(sub_cdf)), height=380), use_container_width=True)

with tab_sil_k:
    if eval_res is not None:
        st.plotly_chart(plot_silhouette_curve(eval_res["metrics_df"], eval_res["best_silhouette_k"], height=400), use_container_width=True)
        st.dataframe(eval_res["metrics_df"], use_container_width=True, hide_index=True)

with tab_centroids:
    st.markdown("#### Centroids (Original Feature Units)")
    st.dataframe(res["centroids_orig"], use_container_width=True, hide_index=True)
    st.markdown("#### Centroids (Standardized Z-Scores)")
    st.dataframe(res["centroids_z"], use_container_width=True, hide_index=True)

with tab_table:
    display_cols = [
        c
        for c in [
            "District",
            "State",
            "Cluster_ID",
            "Cluster_Label",
            "Composite_Fitness_Score",
            "Sample_Silhouette",
            "Historical_Selections",
            "Selection_Rate",
        ]
        if c in res["clustered_df"].columns
    ]
    out_tbl = res["clustered_df"][display_cols].rename(columns={"Composite_Fitness_Score": "Average Fitness Score"})
    st.dataframe(out_tbl, use_container_width=True, height=380)
    st.download_button(
        label="Download Clustering Results as CSV",
        data=res["clustered_df"].to_csv(index=False),
        file_name="sportscope_clustered_districts.csv",
        mime="text/csv",
        type="primary",
    )

    runs = list_clustering_runs(limit=8)
    if runs:
        st.markdown("#### SQLite Model Run History")
        st.dataframe(pd.DataFrame(runs), use_container_width=True, hide_index=True)
