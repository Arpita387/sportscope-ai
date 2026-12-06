"""Page 8: Report Generation — Executive Analytics View & PDF/CSV Export."""

import pandas as pd
import streamlit as st

from modules.database import list_reports, save_report_record
from modules.report_generator import generate_pdf_report
from modules.validation import check_historical_columns, compute_historical_validation
from modules.visualization import (
    plot_cluster_distribution,
    plot_gradient_area_trend,
    plot_sparkline,
)
from utils.constants import CLUSTER_LABEL_COLORS
from utils.helpers import render_demo_notice_if_needed

df = st.session_state["df_active"]
clust = st.session_state.get("clustering_result")
eval_res = st.session_state.get("eval_result")
val_res = st.session_state.get("validation_result")

if val_res is None and clust is not None and check_historical_columns(clust["clustered_df"])["is_available"]:
    val_res = compute_historical_validation(clust["clustered_df"])
    st.session_state["validation_result"] = val_res

active_export = clust["clustered_df"] if clust is not None else df

# Header Action Bar (Image 4 style)
top_l, top_r1, top_r2 = st.columns([2.4, 1.0, 1.0])
with top_l:
    st.title("Executive Analytics & Report Builder")
    st.caption(
        f"Active Source: `{st.session_state.get('dataset_name')}` • "
        f"{len(df)} districts across {df['State'].nunique() if 'State' in df.columns else 0} states"
    )
with top_r1:
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    st.download_button(
        label="Export District CSV",
        data=active_export.to_csv(index=False),
        file_name="sportscope_district_results.csv",
        mime="text/csv",
        use_container_width=True,
    )
with top_r2:
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    build_top = st.button("Create PDF Report", type="primary", use_container_width=True)

render_demo_notice_if_needed()

# 4 KPI Cards with Inline Sparklines (Image 4 style)
k1, k2, k3, k4 = st.columns(4)
state_means = df.groupby("State")["Composite_Fitness_Score"].mean().sort_values().tolist() if "Composite_Fitness_Score" in df.columns else [0]
dist_scores = df["Composite_Fitness_Score"].dropna().sort_values().tolist() if "Composite_Fitness_Score" in df.columns else [0]
sel_rates = df["Selection_Rate"].dropna().sort_values().tolist() if "Selection_Rate" in df.columns else [0]
part_vals = df["Total_Participants"].dropna().sort_values().tolist() if "Total_Participants" in df.columns else [0]

with k1:
    st.markdown('<div class="dark-card"><div class="card-title">Mean Fitness Index</div>'
                f'<div class="kpi-num">{pd.Series(dist_scores).mean():.1f}</div>'
                '<div class="kpi-delta">Across all active districts</div></div>', unsafe_allow_html=True)
    st.plotly_chart(plot_sparkline(state_means[-14:], "#10B981"), use_container_width=True, key="rep_spark_1")

with k2:
    tot_p = int(sum(part_vals)) if part_vals != [0] else len(df)
    st.markdown('<div class="dark-card"><div class="card-title">Total Participants</div>'
                f'<div class="kpi-num">{tot_p:,}</div>'
                f'<div class="kpi-delta">{len(df)} districts assessed</div></div>', unsafe_allow_html=True)
    st.plotly_chart(plot_sparkline(part_vals[-14:], "#3B82F6"), use_container_width=True, key="rep_spark_2")

with k3:
    tot_sel = int(pd.to_numeric(df["Historical_Selections"], errors="coerce").sum()) if "Historical_Selections" in df.columns else 0
    st.markdown('<div class="dark-card"><div class="card-title">Historical Selections</div>'
                f'<div class="kpi-num">{tot_sel:,}</div>'
                f'<div class="kpi-delta">Mean rate {pd.Series(sel_rates).mean():.2f}%</div></div>', unsafe_allow_html=True)
    st.plotly_chart(plot_sparkline(sel_rates[-14:], "#10B981"), use_container_width=True, key="rep_spark_3")

with k4:
    sil = clust["silhouette_score"] if clust is not None else 0.0
    k_cnt = clust["n_clusters"] if clust is not None else 0
    st.markdown('<div class="dark-card"><div class="card-title">Clustering Quality (Silhouette)</div>'
                f'<div class="kpi-num">{sil:.3f}</div>'
                f'<div class="kpi-delta">k = {k_cnt} talent-density tiers</div></div>', unsafe_allow_html=True)
    st.plotly_chart(plot_sparkline([0.22, 0.28, 0.34, sil], "#F59E0B"), use_container_width=True, key="rep_spark_4")

# Mid Row: State Trajectory + Cluster Donut (Image 4 style)
m_l, m_r = st.columns([1.35, 1.0])
with m_l:
    if "Composite_Fitness_Score" in active_export.columns:
        st.plotly_chart(
            plot_gradient_area_trend(active_export, metric="Composite_Fitness_Score", title="State-Level Fitness Performance Trajectory", height=360),
            use_container_width=True,
            key="rep_trend_chart",
        )
with m_r:
    if clust is not None:
        st.plotly_chart(plot_cluster_distribution(clust["summary_df"], chart_type="pie", height=360), use_container_width=True, key="rep_cluster_donut")

# Bottom Row: Top Districts | Scouting Alerts | Executive Summary (Image 4 style)
b_l, b_m, b_r = st.columns([1.05, 1.0, 1.15])
with b_l:
    st.markdown("#### Top Districts")
    top_d = active_export.sort_values("Composite_Fitness_Score", ascending=False).head(5) if "Composite_Fitness_Score" in active_export.columns else active_export.head(5)
    html_top = '<div class="dark-card">'
    for _, row in top_d.iterrows():
        score = float(row.get("Composite_Fitness_Score", 0))
        html_top += f"""
        <div class="prog-row">
            <div class="prog-label-line">
                <span><strong>{row['District']}</strong> <span style="color:#94A3B8;font-size:0.75rem;">({row['State']})</span></span>
                <span style="color:#34D399;font-weight:700;">{score:.1f}</span>
            </div>
            <div class="prog-track"><div class="prog-fill" style="width:{min(100,score):.1f}%;"></div></div>
        </div>
        """
    html_top += "</div>"
    st.markdown(html_top, unsafe_allow_html=True)

with b_m:
    st.markdown("#### Exceptions & Alerts")
    alert_box = '<div class="dark-card">'
    if val_res and val_res.get("available"):
        under = val_res.get("under_represented_df")
        if under is not None and not under.empty:
            alert_box += f"""
            <div class="alert-row amber">
                <div>⚠️</div>
                <div>
                    <div class="alert-title">{len(under)} Under-Represented Districts</div>
                    <div class="alert-sub">Top gap: {under.iloc[0]['District']} ({under.iloc[0]['State']})</div>
                </div>
            </div>
            """
    if clust is not None:
        dev_n = int((clust["clustered_df"]["Cluster_Label"] == "Development Priority").sum())
        alert_box += f"""
        <div class="alert-row red">
            <div>🔻</div>
            <div>
                <div class="alert-title">{dev_n} Development Priority Districts</div>
                <div class="alert-sub">Require foundational training &amp; infrastructure</div>
            </div>
        </div>
        """
    alert_box += """
        <div class="alert-row blue">
            <div>ℹ️</div>
            <div>
                <div class="alert-title">Validation Scope</div>
                <div class="alert-sub">Clusters indicate fitness potential, not guaranteed selection</div>
            </div>
        </div>
    </div>
    """
    st.markdown(alert_box, unsafe_allow_html=True)

with b_r:
    st.markdown("#### Executive Summary")
    bullets = []
    if "Composite_Fitness_Score" in active_export.columns:
        best_st = active_export.groupby("State")["Composite_Fitness_Score"].mean().idxmax()
        best_val = active_export.groupby("State")["Composite_Fitness_Score"].mean().max()
        bullets.append(f"<b>{best_st}</b> leads state averages with composite score <b>{best_val:.1f}</b>.")
    if clust is not None:
        top_c = clust["summary_df"].iloc[0]
        bullets.append(f"<b>{top_c['District_Count']} districts</b> ({top_c['Share_Pct']}%) fall into <b>{top_c['Cluster_Label']}</b>.")
    if val_res and val_res.get("available") and not val_res["corr_df"].empty:
        r0 = val_res["corr_df"].iloc[0]
        bullets.append(f"Fitness vs. selection correlation: Pearson <b>r = {r0['Pearson_r']:.3f}</b> (Spearman <b>rho = {r0['Spearman_rho']:.3f}</b>).")
    bullets.append("All metrics update dynamically from the active dataset and latest K-Means run.")
    sum_html = '<div class="dark-card"><ul style="margin:0; padding-left:1.1rem; color:#CBD5E1; font-size:0.85rem; line-height:1.6;">'
    for b in bullets:
        sum_html += f"<li style='margin-bottom:6px;'>{b}</li>"
    sum_html += "</ul></div>"
    st.markdown(sum_html, unsafe_allow_html=True)

st.divider()

# PDF Report Configuration & Downloads
ALL_SECTIONS = [
    "Project Introduction",
    "Dataset Overview",
    "Data Preprocessing Methodology",
    "Fitness-Test Analysis",
    "K-Means Methodology",
    "Optimal Cluster Selection",
    "Cluster Descriptions",
    "District-Level Findings",
    "State-Level Findings",
    "Historical Validation Results",
    "Graphs & Visualizations",
    "Limitations",
    "Conclusion",
]

cfg_l, cfg_r = st.columns([1.4, 1.0])
with cfg_l:
    report_title = st.text_input("PDF Report Title", value="District-Level Sports Talent-Density Mapping Analysis")
    selected_sections = st.multiselect("PDF Sections to Include", options=ALL_SECTIONS, default=ALL_SECTIONS)
with cfg_r:
    st.markdown("#### Additional CSV Exports")
    if clust is not None:
        st.download_button(
            label="Download Cluster Summary CSV",
            data=clust["summary_df"].to_csv(index=False),
            file_name="sportscope_cluster_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
    if "Composite_Fitness_Score" in active_export.columns:
        st_summary = active_export.groupby("State", as_index=False).agg(
            Districts=("District", "count"),
            Mean_Composite_Fitness=("Composite_Fitness_Score", "mean"),
        ).round(2)
        st.download_button(
            label="Download State-Level Summary CSV",
            data=st_summary.to_csv(index=False),
            file_name="sportscope_state_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )

build_bottom = st.button("Generate & Download PDF Report", type="primary")
if build_top or build_bottom:
    try:
        with st.spinner("Rendering Matplotlib figures and compiling executive PDF..."):
            pdf_bytes = generate_pdf_report(
                report_title=report_title,
                df=df,
                dataset_name=st.session_state.get("dataset_name", "dataset.csv"),
                is_demo=st.session_state.get("is_demo_data", True),
                preprocessing_log=st.session_state.get("preprocessing_log", []),
                clustering_result=clust,
                eval_result=eval_res,
                validation_result=val_res,
                selected_sections=selected_sections,
            )
            st.session_state["generated_pdf_bytes"] = pdf_bytes
            save_report_record(
                title=report_title,
                dataset_name=st.session_state.get("dataset_name", "dataset.csv"),
                n_clusters=clust["n_clusters"] if clust else None,
                fmt="PDF",
                notes=f"{len(selected_sections)} sections included",
            )
        st.success("PDF report compiled and logged to SQLite!")
    except Exception as exc:
        st.error(f"PDF generation failed: {exc}")

if st.session_state.get("generated_pdf_bytes"):
    st.download_button(
        label="Download Compiled PDF Report",
        data=st.session_state["generated_pdf_bytes"],
        file_name="SPORTSCOPE_AI_Report.pdf",
        mime="application/pdf",
        type="primary",
    )

with st.expander("Generated Reports History (SQLite Log)"):
    rep_hist = list_reports(limit=15)
    if rep_hist:
        st.dataframe(pd.DataFrame(rep_hist), use_container_width=True, hide_index=True)
    else:
        st.caption("No reports generated yet.")
