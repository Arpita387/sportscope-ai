"""Automated PDF and CSV report generation module using ReportLab and Matplotlib."""

from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from utils.constants import APP_NAME, APP_TAGLINE, FITNESS_SCORE_COLUMNS, PROJECT_ID


def _fig_to_png_buffer(fig: plt.Figure) -> BytesIO:
    """Save a Matplotlib figure into an in-memory PNG buffer and close it."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _make_state_chart(df: pd.DataFrame) -> Optional[BytesIO]:
    if "Composite_Fitness_Score" not in df.columns or "State" not in df.columns:
        return None
    st_df = df.groupby("State")["Composite_Fitness_Score"].mean().sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh(st_df.index, st_df.values, color="#10B981", edgecolor="#0A1628", linewidth=0.5)
    ax.set_title("Top 15 States by Mean Composite Fitness Score", fontsize=11, fontweight="bold", color="#0A1628")
    ax.set_xlabel("Composite Fitness Score")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    return _fig_to_png_buffer(fig)


def _make_elbow_silhouette_chart(eval_result: Optional[Dict[str, Any]]) -> Optional[BytesIO]:
    if not eval_result or "metrics_df" not in eval_result:
        return None
    mdf = eval_result["metrics_df"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.2))
    ax1.plot(mdf["k"], mdf["Inertia"], marker="o", color="#0F223D", linewidth=2)
    ax1.set_title("Elbow Method (Inertia)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("k")
    ax1.set_ylabel("Inertia")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.bar(mdf["k"], mdf["Silhouette_Score"], color="#3B82F6")
    ax2.set_title("Silhouette Score by k", fontsize=10, fontweight="bold")
    ax2.set_xlabel("k")
    ax2.set_ylabel("Silhouette Score")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    return _fig_to_png_buffer(fig)


def _make_pca_chart(clustering_result: Optional[Dict[str, Any]]) -> Optional[BytesIO]:
    if not clustering_result:
        return None
    cdf = clustering_result["clustered_df"]
    color_map = clustering_result["color_map"]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for (cid, lbl), grp in cdf.groupby(["Cluster_ID", "Cluster_Label"]):
        ax.scatter(
            grp["PCA_1"],
            grp["PCA_2"],
            label=f"C{cid}: {lbl}",
            color=color_map.get(int(cid), "#3B82F6"),
            alpha=0.85,
            edgecolors="white",
            s=55,
        )
    ev = clustering_result.get("pca_explained_variance", [0, 0])
    ax.set_title("PCA 2D Projection of K-Means Clusters", fontsize=11, fontweight="bold", color="#0A1628")
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, linestyle="--", alpha=0.35)
    return _fig_to_png_buffer(fig)


def _make_validation_chart(df: pd.DataFrame) -> Optional[BytesIO]:
    if not {"Composite_Fitness_Score", "Selection_Rate"}.issubset(df.columns):
        return None
    sub = df[["Composite_Fitness_Score", "Selection_Rate"]].dropna()
    if sub.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.scatter(sub["Composite_Fitness_Score"], sub["Selection_Rate"], color="#1E3A5F", alpha=0.75, s=42)
    if len(sub) >= 2:
        m, b = np.polyfit(sub["Composite_Fitness_Score"], sub["Selection_Rate"], 1)
        xs = np.linspace(sub["Composite_Fitness_Score"].min(), sub["Composite_Fitness_Score"].max(), 50)
        ax.plot(xs, m * xs + b, color="#10B981", linewidth=2, linestyle="--", label="Linear Trend")
        ax.legend(fontsize=8)
    ax.set_title("Composite Fitness Score vs. Historical Selection Rate (%)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Composite Fitness Score")
    ax.set_ylabel("Selection Rate (%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    return _fig_to_png_buffer(fig)


def _styled_table(data: List[List[Any]], col_widths: Optional[List[float]] = None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F223D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    report_title: str,
    df: pd.DataFrame,
    dataset_name: str,
    is_demo: bool,
    preprocessing_log: List[str],
    clustering_result: Optional[Dict[str, Any]] = None,
    eval_result: Optional[Dict[str, Any]] = None,
    validation_result: Optional[Dict[str, Any]] = None,
    selected_sections: Optional[List[str]] = None,
) -> bytes:
    """Build a multi-section executive PDF analytical report using ReportLab."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "SportTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=colors.HexColor("#0A1628"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SportH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0F223D"),
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "SportBody",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    note_style = ParagraphStyle(
        "SportNote",
        parent=styles["BodyText"],
        fontSize=8.8,
        leading=12.5,
        textColor=colors.HexColor("#92400E"),
        backColor=colors.HexColor("#FEF3C7"),
        borderPadding=6,
        spaceAfter=8,
    )

    sections = set(
        selected_sections
        or [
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
    )

    story: List[Any] = []
    story.append(Paragraph(f"{APP_NAME} — Analytical Intelligence Report", title_style))
    story.append(Paragraph(f"<b>{report_title}</b> | Project ID: {PROJECT_ID}", body_style))
    story.append(
        Paragraph(
            f"<i>{APP_TAGLINE}</i><br/>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | "
            f"Dataset: <b>{dataset_name}</b> ({'DEMO DATA - Synthetic' if is_demo else 'User Uploaded Dataset'})",
            body_style,
        )
    )
    story.append(Spacer(1, 6))

    if is_demo:
        story.append(
            Paragraph(
                "<b>DEMO DATA DISCLAIMER:</b> This report was generated using synthetic demonstration records. "
                "Fitness scores and historical selection values do not represent official government statistics.",
                note_style,
            )
        )

    # 1. Project Introduction
    if "Project Introduction" in sections:
        story.append(Paragraph("1. Project Introduction", h2_style))
        story.append(
            Paragraph(
                "SPORTSCOPE AI is an unsupervised machine learning analytics platform designed to segment "
                "Indian districts into talent-density potential tiers based on multi-parameter youth fitness-test "
                "distributions and demographic characteristics. Clusters represent district-level fitness-based "
                "potential indicators to support evidence-led sports scouting and grassroots development planning.",
                body_style,
            )
        )

    # 2. Dataset Overview
    if "Dataset Overview" in sections:
        story.append(Paragraph("2. Dataset Overview", h2_style))
        n_states = int(df["State"].nunique()) if "State" in df.columns else 0
        n_dist = int(df["District"].nunique()) if "District" in df.columns else len(df)
        tot_part = int(pd.to_numeric(df["Total_Participants"], errors="coerce").sum()) if "Total_Participants" in df.columns else 0
        avg_fit = float(pd.to_numeric(df["Composite_Fitness_Score"], errors="coerce").mean()) if "Composite_Fitness_Score" in df.columns else 0.0
        tot_sel = int(pd.to_numeric(df["Historical_Selections"], errors="coerce").sum()) if "Historical_Selections" in df.columns else 0
        overview_tbl = [
            ["Metric", "Value"],
            ["States / UTs Covered", str(n_states)],
            ["Districts Analyzed", str(n_dist)],
            ["Total Participants Represented", f"{tot_part:,}"],
            ["Mean Composite Fitness Score", f"{avg_fit:.2f}"],
            ["Total Historical Selections", f"{tot_sel:,}"],
        ]
        story.append(_styled_table(overview_tbl, col_widths=[3.2 * inch, 3.2 * inch]))
        story.append(Spacer(1, 8))

    # 3. Data Preprocessing Methodology
    if "Data Preprocessing Methodology" in sections:
        story.append(Paragraph("3. Data Preprocessing Methodology", h2_style))
        story.append(
            Paragraph(
                "SPORTSCOPE AI enforces explicit data quality checks: missing values and invalid cells are flagged "
                "without silent modification, duplicates are audited, and numerical features are standardized via "
                "StandardScaler (zero mean, unit variance) prior to K-Means modeling.",
                body_style,
            )
        )
        for item in preprocessing_log[:8]:
            story.append(Paragraph(f"• {item}", body_style))

    # 4. Fitness-Test Analysis
    if "Fitness-Test Analysis" in sections:
        story.append(Paragraph("4. Fitness-Test Analysis", h2_style))
        avail_fit = [c for c in FITNESS_SCORE_COLUMNS if c in df.columns]
        if avail_fit:
            fit_tbl = [["Fitness Parameter", "Mean", "Std Dev", "Min", "Max"]]
            for col in avail_fit:
                s = pd.to_numeric(df[col], errors="coerce").dropna()
                if not s.empty:
                    fit_tbl.append(
                        [
                            col.replace("_Test_Score", "").replace("_", " "),
                            f"{s.mean():.2f}",
                            f"{s.std():.2f}",
                            f"{s.min():.1f}",
                            f"{s.max():.1f}",
                        ]
                    )
            story.append(_styled_table(fit_tbl, col_widths=[2.2 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch]))
            story.append(Spacer(1, 8))

    # 5. K-Means Methodology
    if "K-Means Methodology" in sections:
        story.append(Paragraph("5. K-Means Machine Learning Methodology", h2_style))
        story.append(
            Paragraph(
                "Analytical pipeline: Data Collection → Quality Validation → Feature Selection → StandardScaler "
                "Normalization → Elbow & Silhouette Evaluation → K-Means++ Clustering → PCA 2D Projection → "
                "Centroid-Based Cluster Labeling → Historical Validation.",
                body_style,
            )
        )

    # 6. Optimal Cluster Selection
    if "Optimal Cluster Selection" in sections:
        story.append(Paragraph("6. Optimal Cluster Selection", h2_style))
        if eval_result is not None:
            story.append(
                Paragraph(
                    f"Evaluated k across {eval_result['metrics_df']['k'].min()}–{eval_result['metrics_df']['k'].max()} "
                    f"on {eval_result['n_valid_samples']} complete district records. Elbow heuristic suggested "
                    f"<b>k = {eval_result['elbow_k']}</b>; Silhouette analysis peaked at <b>k = {eval_result['best_silhouette_k']}</b>; "
                    f"recommended k = <b>{eval_result['recommended_k']}</b>.",
                    body_style,
                )
            )
        else:
            story.append(Paragraph("Cluster evaluation curve was not executed in this session.", body_style))

    # 7. Cluster Descriptions
    if "Cluster Descriptions" in sections:
        story.append(Paragraph("7. Cluster Descriptions", h2_style))
        if clustering_result is not None:
            story.append(
                Paragraph(
                    f"Final model trained with <b>k = {clustering_result['n_clusters']}</b> clusters, achieving "
                    f"Silhouette Score = <b>{clustering_result['silhouette_score']:.4f}</b> and Inertia = "
                    f"<b>{clustering_result['inertia']:.2f}</b>.",
                    body_style,
                )
            )
            sum_df = clustering_result["summary_df"]
            tbl_data = [["ID", "Cluster Label", "Districts", "Share (%)", "Mean Fitness", "Avg Sel. Rate (%)"]]
            for _, r in sum_df.iterrows():
                tbl_data.append(
                    [
                        str(int(r["Cluster_ID"])),
                        str(r["Cluster_Label"]),
                        str(int(r["District_Count"])),
                        f"{r['Share_Pct']:.1f}%",
                        f"{r.get('Avg_Composite_Fitness', 0):.2f}",
                        f"{r.get('Avg_Selection_Rate', 0):.2f}" if "Avg_Selection_Rate" in r else "N/A",
                    ]
                )
            story.append(_styled_table(tbl_data, col_widths=[0.4 * inch, 2.3 * inch, 0.8 * inch, 0.8 * inch, 1.0 * inch, 1.1 * inch]))
            story.append(Spacer(1, 8))
        else:
            story.append(Paragraph("Run K-Means Clustering on Page 4 to include cluster profiles.", body_style))

    # 8. District-Level Findings
    if "District-Level Findings" in sections and "Composite_Fitness_Score" in df.columns:
        story.append(Paragraph("8. District-Level Findings (Top 10 by Composite Fitness Score)", h2_style))
        base_df = clustering_result["clustered_df"] if clustering_result is not None else df
        top_d = base_df.sort_values("Composite_Fitness_Score", ascending=False).head(10)
        dtbl = [["District", "State", "Composite Fitness", "Cluster Label" if "Cluster_Label" in top_d.columns else "Participants"]]
        for _, r in top_d.iterrows():
            dtbl.append(
                [
                    str(r["District"]),
                    str(r["State"]),
                    f"{float(r['Composite_Fitness_Score']):.2f}",
                    str(r["Cluster_Label"]) if "Cluster_Label" in top_d.columns else str(int(r.get("Total_Participants", 0))),
                ]
            )
        story.append(_styled_table(dtbl, col_widths=[1.7 * inch, 1.5 * inch, 1.2 * inch, 2.0 * inch]))
        story.append(Spacer(1, 8))

    # 9. State-Level Findings
    if "State-Level Findings" in sections and "Composite_Fitness_Score" in df.columns:
        story.append(Paragraph("9. State-Level Findings (Top 10 States)", h2_style))
        st_sum = (
            df.groupby("State", as_index=False)
            .agg(Districts=("District", "count"), Mean_Fitness=("Composite_Fitness_Score", "mean"))
            .sort_values("Mean_Fitness", ascending=False)
            .head(10)
        )
        stbl = [["State", "Districts Analyzed", "Mean Composite Fitness"]]
        for _, r in st_sum.iterrows():
            stbl.append([str(r["State"]), str(int(r["Districts"])), f"{float(r['Mean_Fitness']):.2f}"])
        story.append(_styled_table(stbl, col_widths=[2.6 * inch, 1.8 * inch, 2.0 * inch]))
        story.append(Spacer(1, 8))

    # 10. Historical Validation Results
    if "Historical Validation Results" in sections:
        story.append(Paragraph("10. Historical Validation Results", h2_style))
        if validation_result and validation_result.get("available"):
            corr_df = validation_result.get("corr_df")
            if corr_df is not None and not corr_df.empty:
                ctbl = [["Fitness Indicator", "Target", "Pearson r", "Spearman rho"]]
                for _, r in corr_df.iterrows():
                    ctbl.append([str(r["Fitness_Indicator"]), str(r["Target"]), f"{r['Pearson_r']:.3f}", f"{r['Spearman_rho']:.3f}"])
                story.append(_styled_table(ctbl, col_widths=[2.2 * inch, 1.8 * inch, 1.2 * inch, 1.2 * inch]))
                story.append(Spacer(1, 6))
            under = validation_result.get("under_represented_df")
            if under is not None and not under.empty:
                story.append(
                    Paragraph(
                        f"Identified <b>{len(under)}</b> district(s) with above-median fitness scores and below-median "
                        f"historical selection rates (top examples: {', '.join(under['District'].head(5).tolist())}).",
                        body_style,
                    )
                )
        else:
            story.append(Paragraph("Historical validation results not available or not executed.", body_style))

    # 11. Graphs & Visualizations
    if "Graphs & Visualizations" in sections:
        story.append(PageBreak())
        story.append(Paragraph("11. Graphs & Visualizations", h2_style))
        for chart_buf in [
            _make_state_chart(df),
            _make_elbow_silhouette_chart(eval_result),
            _make_pca_chart(clustering_result),
            _make_validation_chart(df),
        ]:
            if chart_buf is not None:
                story.append(RLImage(chart_buf, width=6.6 * inch, height=3.4 * inch))
                story.append(Spacer(1, 8))

    # 12. Limitations
    if "Limitations" in sections:
        story.append(Paragraph("12. Limitations", h2_style))
        lims = [
            "District-level averages mask intra-district disparities across schools, age brackets, and gender groups.",
            "Fitness test indicators reflect physical readiness rather than guaranteed sport-specific skill or match temperament.",
            "Historical selection outcomes depend on trial access, coaching availability, and infrastructure, not fitness alone.",
            "K-Means assumes roughly convex cluster shapes in standardized feature space and is sensitive to feature selection.",
        ]
        for l in lims:
            story.append(Paragraph(f"• {l}", body_style))

    # 13. Conclusion
    if "Conclusion" in sections:
        story.append(Paragraph("13. Conclusion", h2_style))
        story.append(
            Paragraph(
                "SPORTSCOPE AI demonstrates how unsupervised clustering combined with transparent statistical validation "
                "can highlight high-potential and under-scouted districts across India, supporting targeted sports "
                "assessment camps and equitable grassroots resource allocation.",
                body_style,
            )
        )

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
