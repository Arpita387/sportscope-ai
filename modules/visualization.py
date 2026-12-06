"""Interactive dark-mode Plotly visualization builders and GeoJSON helpers for SPORTSCOPE AI."""

import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests

from utils.constants import (
    CLUSTER_LABEL_COLORS,
    FITNESS_SCORE_COLUMNS,
    INDIA_DISTRICTS_GEOJSON_PATH,
    INDIA_STATES_GEOJSON_PATH,
    PUBLIC_INDIA_DISTRICTS_GEOJSON_URLS,
    PUBLIC_INDIA_STATES_GEOJSON_URLS,
)


def _apply_theme(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Apply consistent SPORTSCOPE AI dark sports-tech styling to every Plotly figure."""
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=title,
            font=dict(size=15, color="#F8FAFC", family="Plus Jakarta Sans, Inter, sans-serif"),
            x=0.01,
        )
        if title
        else None,
        height=height,
        margin=dict(l=20, r=20, t=48 if title else 16, b=24),
        paper_bgcolor="#0F1A2E",
        plot_bgcolor="#0B1324",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        hoverlabel=dict(bgcolor="#070E1A", bordercolor="#10B981", font=dict(color="#F8FAFC", size=12)),
        legend=dict(
            bgcolor="rgba(11,19,36,0.88)",
            bordercolor="#1E2E4A",
            borderwidth=1,
            font=dict(color="#E2E8F0", size=11),
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#182742", linecolor="#263959", zerolinecolor="#263959")
    fig.update_yaxes(showgrid=True, gridcolor="#182742", linecolor="#263959", zerolinecolor="#263959")
    return fig


def plot_health_gauge(score: float, max_val: float = 100.0, height: int = 165) -> go.Figure:
    """Semi-donut radial arc gauge inspired by sports performance command dashboards."""
    pct = max(0.0, min(1.0, float(score) / max_val))
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(float(score), 1),
            number={"suffix": f" / {int(max_val)}", "font": {"size": 24, "color": "#FFFFFF", "family": "Plus Jakarta Sans"}},
            gauge={
                "axis": {"range": [0, max_val], "visible": False},
                "bar": {"color": "#10B981", "thickness": 0.85},
                "bgcolor": "#1A2740",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, max_val * 0.5], "color": "rgba(239,68,68,0.16)"},
                    {"range": [max_val * 0.5, max_val * 0.75], "color": "rgba(59,130,246,0.16)"},
                    {"range": [max_val * 0.75, max_val], "color": "rgba(16,185,129,0.16)"},
                ],
            },
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=14, r=14, t=12, b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_sparkline(values: List[float], color: str = "#10B981", height: int = 58) -> go.Figure:
    """Compact glowing area sparkline for KPI cards."""
    fig = go.Figure(
        go.Scatter(
            y=values,
            mode="lines",
            line=dict(color=color, width=2.4, shape="spline"),
            fill="tozeroy",
            fillcolor=f"rgba({int(color[1:3],16)}, {int(color[3:5],16)}, {int(color[5:7],16)}, 0.18)",
            hoverinfo="y",
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=4, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def plot_gradient_area_trend(
    df: pd.DataFrame,
    metric: str = "Composite_Fitness_Score",
    title: str = "State-Wise Fitness Performance Trajectory",
    height: int = 380,
) -> go.Figure:
    """Glowing emerald gradient area line chart across states (ordered by performance)."""
    st_df = (
        df.groupby("State", as_index=False)[metric]
        .mean()
        .round(2)
        .sort_values(metric, ascending=True)
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=st_df["State"],
            y=st_df[metric],
            mode="lines+markers",
            name=metric.replace("_", " "),
            line=dict(color="#10B981", width=3, shape="spline"),
            marker=dict(size=8, color="#34D399", line=dict(color="#070E1A", width=1.5)),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.18)",
        )
    )
    fig.update_xaxes(tickangle=-35)
    return _apply_theme(fig, title, height=height)


def plot_state_performance_bar(df: pd.DataFrame, metric: str = "Composite_Fitness_Score", height: int = 440) -> go.Figure:
    """Horizontal bar chart comparing state-level average performance."""
    state_df = (
        df.groupby("State", as_index=False)[metric]
        .mean()
        .round(2)
        .sort_values(metric, ascending=True)
    )
    fig = px.bar(
        state_df,
        x=metric,
        y="State",
        orientation="h",
        color=metric,
        color_continuous_scale=["#1E3A5F", "#3B82F6", "#10B981"],
        text=metric,
    )
    fig.update_traces(textposition="outside", textfont=dict(color="#E2E8F0"))
    fig.update_coloraxes(showscale=False)
    return _apply_theme(fig, f"State-Wise Average {metric.replace('_', ' ')}", height=max(height, 22 * len(state_df) + 90))


def plot_district_ranking_bar(
    df: pd.DataFrame,
    metric: str = "Composite_Fitness_Score",
    top_n: int = 15,
    ascending: bool = False,
    height: int = 430,
) -> go.Figure:
    """Horizontal bar chart for top or bottom districts by a fitness metric."""
    sub = df[["District", "State", metric]].dropna().sort_values(metric, ascending=ascending).head(top_n)
    sub = sub.iloc[::-1].copy()
    sub["Label"] = sub["District"] + " (" + sub["State"] + ")"
    fig = px.bar(
        sub,
        x=metric,
        y="Label",
        orientation="h",
        color=metric,
        color_continuous_scale=["#3B82F6", "#10B981"] if not ascending else ["#EF4444", "#F59E0B"],
        text=metric,
        custom_data=["District", "State"],
    )
    fig.update_traces(textposition="outside", textfont=dict(color="#E2E8F0"))
    fig.update_coloraxes(showscale=False)
    direction = "Lowest" if ascending else "Top"
    return _apply_theme(fig, f"{direction} {len(sub)} Districts by {metric.replace('_', ' ')}", height=height)


def plot_gender_distribution(df: pd.DataFrame, height: int = 400) -> go.Figure:
    """Grouped bar chart of Male vs Female participation across states."""
    agg = df.groupby("State", as_index=False)[["Male_Participants", "Female_Participants"]].sum()
    agg["Total"] = agg["Male_Participants"] + agg["Female_Participants"]
    agg = agg.sort_values("Total", ascending=False).head(15)
    melted = agg.melt(
        id_vars="State",
        value_vars=["Male_Participants", "Female_Participants"],
        var_name="Gender",
        value_name="Participants",
    )
    melted["Gender"] = melted["Gender"].str.replace("_Participants", "")
    fig = px.bar(
        melted,
        x="State",
        y="Participants",
        color="Gender",
        barmode="group",
        color_discrete_map={"Male": "#3B82F6", "Female": "#10B981"},
    )
    fig.update_xaxes(tickangle=-35)
    return _apply_theme(fig, "Gender-Wise Participation Distribution (Top 15 States)", height=height)


def plot_age_distribution(df: pd.DataFrame, height: int = 380) -> go.Figure:
    """Histogram of district average ages."""
    fig = px.histogram(
        df.dropna(subset=["Average_Age"]),
        x="Average_Age",
        nbins=18,
        marginal="box",
        color_discrete_sequence=["#3B82F6"],
    )
    return _apply_theme(fig, "District Average Age Distribution", height=height)


def plot_fitness_parameter_means(df: pd.DataFrame, avail_fitness: List[str], height: int = 380) -> go.Figure:
    """Comparison bar chart of average scores across available fitness parameters."""
    means = df[avail_fitness].mean().round(2).reset_index()
    means.columns = ["Parameter", "Mean_Score"]
    means["Parameter"] = means["Parameter"].str.replace("_Test_Score", "").str.replace("_", " ")
    fig = px.bar(
        means,
        x="Parameter",
        y="Mean_Score",
        color="Mean_Score",
        text="Mean_Score",
        color_continuous_scale=["#1E3A5F", "#3B82F6", "#10B981"],
    )
    fig.update_traces(textposition="outside", textfont=dict(color="#E2E8F0"))
    fig.update_coloraxes(showscale=False)
    return _apply_theme(fig, "Average Performance Across Fitness Parameters", height=height)


def plot_parameter_histogram(df: pd.DataFrame, param: str, height: int = 390) -> go.Figure:
    """Distribution histogram for a selected fitness parameter."""
    fig = px.histogram(
        df.dropna(subset=[param]),
        x=param,
        nbins=22,
        marginal="rug",
        color_discrete_sequence=["#10B981"],
    )
    return _apply_theme(fig, f"Distribution of {param.replace('_', ' ')}", height=height)


def plot_parameter_boxplot(df: pd.DataFrame, params: List[str], height: int = 420) -> go.Figure:
    """Box plot comparing spread and outliers across fitness parameters."""
    melted = df[params].melt(var_name="Parameter", value_name="Score").dropna()
    melted["Parameter"] = melted["Parameter"].str.replace("_Test_Score", "").str.replace("_", " ")
    fig = px.box(
        melted,
        x="Parameter",
        y="Score",
        color="Parameter",
        points="outliers",
        color_discrete_sequence=["#10B981", "#3B82F6", "#F59E0B", "#06B6D4", "#8B5CF6", "#EC4899"],
    )
    fig.update_layout(showlegend=False)
    return _apply_theme(fig, "Fitness Parameter Comparison (Box Plot)", height=height)


def plot_correlation_heatmap(df: pd.DataFrame, cols: List[str], height: int = 480) -> go.Figure:
    """Interactive correlation heatmap across selected numeric metrics."""
    corr = df[cols].corr().round(2)
    labels = [c.replace("_Test_Score", "").replace("_", " ") for c in corr.columns]
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            colorscale=[[0.0, "#EF4444"], [0.5, "#13213A"], [1.0, "#10B981"]],
            zmin=-1,
            zmax=1,
            text=corr.values,
            texttemplate="%{text:.2f}",
            textfont={"size": 10, "color": "#F8FAFC"},
        )
    )
    return _apply_theme(fig, "Feature Correlation Matrix (Pearson r)", height=height)


def plot_elbow_curve(metrics_df: pd.DataFrame, elbow_k: int, height: int = 380) -> go.Figure:
    """Distortion Score Elbow curve with vertical dashed elbow line and score annotation."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=metrics_df["k"],
            y=metrics_df["Inertia"],
            mode="lines+markers",
            name="Distortion / Inertia",
            line=dict(color="#38BDF8", width=3),
            marker=dict(size=9, color="#10B981", line=dict(color="#070E1A", width=1.5)),
        )
    )
    elbow_row = metrics_df[metrics_df["k"] == elbow_k]
    if not elbow_row.empty:
        elbow_score = float(elbow_row["Inertia"].iloc[0])
        fig.add_vline(
            x=elbow_k,
            line_dash="dash",
            line_color="#F8FAFC",
            line_width=2,
            annotation_text=f"elbow k = {elbow_k}, score = {elbow_score:.1f}",
            annotation_position="top right",
            annotation_font=dict(color="#34D399", size=12),
        )
    fig.update_xaxes(title="Number of Clusters (k)", dtick=1)
    fig.update_yaxes(title="Distortion Score (Inertia)")
    return _apply_theme(fig, "Distortion Score Elbow for K-Means Clustering", height=height)


def plot_silhouette_curve(metrics_df: pd.DataFrame, best_k: int, height: int = 380) -> go.Figure:
    """Silhouette Score comparison bar chart across k values."""
    colors = ["#10B981" if int(k) == int(best_k) else "#3B82F6" for k in metrics_df["k"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=metrics_df["k"],
                y=metrics_df["Silhouette_Score"],
                marker_color=colors,
                text=metrics_df["Silhouette_Score"],
                textposition="outside",
                textfont=dict(color="#E2E8F0"),
            )
        ]
    )
    fig.update_xaxes(title="Number of Clusters (k)", dtick=1)
    fig.update_yaxes(title="Mean Silhouette Score", range=[0, min(1.0, float(metrics_df["Silhouette_Score"].max()) + 0.15)])
    return _apply_theme(fig, "Silhouette Score Comparison Across k", height=height)


def plot_silhouette_samples_chart(
    clustered_df: pd.DataFrame,
    avg_sil: float,
    color_map: Dict[int, str],
    height: int = 440,
) -> go.Figure:
    """Per-sample Silhouette knife plot grouped by cluster with average silhouette vertical line."""
    fig = go.Figure()
    y_cursor = 10
    y_ticks = []
    y_labels = []

    for cid in sorted(clustered_df["Cluster_ID"].unique()):
        vals = np.sort(clustered_df.loc[clustered_df["Cluster_ID"] == cid, "Sample_Silhouette"].values)
        n = len(vals)
        y_vals = np.arange(y_cursor, y_cursor + n)
        lbl = clustered_df.loc[clustered_df["Cluster_ID"] == cid, "Cluster_Label"].iloc[0]
        color = color_map.get(int(cid), "#3B82F6")

        # Draw horizontal filled polygon for silhouette band
        x_poly = np.concatenate([[0], vals, [0]])
        y_poly = np.concatenate([[y_vals[0]], y_vals, [y_vals[-1]]])
        fig.add_trace(
            go.Scatter(
                x=x_poly,
                y=y_poly,
                fill="toself",
                fillcolor=color,
                line=dict(color=color, width=1),
                opacity=0.82,
                name=f"C{cid}: {lbl}",
                hovertemplate=f"Cluster {cid} ({lbl})<br>Silhouette: %{{x:.3f}}<extra></extra>",
            )
        )
        y_ticks.append(y_cursor + n / 2.0)
        y_labels.append(f"C{cid} ({n})")
        y_cursor += n + 8

    fig.add_vline(
        x=avg_sil,
        line_dash="dash",
        line_color="#EF4444",
        line_width=2.2,
        annotation_text=f"Avg Silhouette: {avg_sil:.3f}",
        annotation_position="top right",
        annotation_font=dict(color="#FCA5A5", size=12),
    )
    fig.update_xaxes(title="Silhouette Coefficient Values", range=[-0.15, 1.0])
    fig.update_yaxes(title="Cluster Label", tickvals=y_ticks, ticktext=y_labels)
    return _apply_theme(
        fig,
        f"Silhouette Plot of K-Means ({len(clustered_df)} Districts in {clustered_df['Cluster_ID'].nunique()} Clusters)",
        height=height,
    )


def plot_intercluster_distance_map(
    intercluster_df: pd.DataFrame,
    color_map: Dict[int, str],
    height: int = 440,
) -> go.Figure:
    """MDS 2D Intercluster Distance Map with bubbles sized by district membership."""
    fig = go.Figure()
    max_mem = max(1, int(intercluster_df["Membership"].max()))
    for _, row in intercluster_df.iterrows():
        cid = int(row["Cluster_ID"])
        mem = int(row["Membership"])
        size_px = 28 + (mem / max_mem) * 62
        color = color_map.get(cid, "#3B82F6")
        fig.add_trace(
            go.Scatter(
                x=[row["MDS_1"]],
                y=[row["MDS_2"]],
                mode="markers+text",
                marker=dict(
                    size=size_px,
                    color=color,
                    opacity=0.45,
                    line=dict(color=color, width=2.5),
                ),
                text=[f"C{cid}<br>({mem})"],
                textposition="middle center",
                textfont=dict(color="#FFFFFF", size=12, family="Plus Jakarta Sans"),
                name=f"C{cid}: {row['Cluster_Label']}",
                hovertemplate=(
                    f"<b>Cluster {cid}: {row['Cluster_Label']}</b><br>"
                    f"Districts: {mem}<br>MDS1: %{{x:.2f}}, MDS2: %{{y:.2f}}<extra></extra>"
                ),
            )
        )
    fig.update_xaxes(title="Intercluster Dimension 1 (MDS)", zeroline=True)
    fig.update_yaxes(title="Intercluster Dimension 2 (MDS)", zeroline=True)
    return _apply_theme(fig, "K-Means Intercluster Distance Map (via MDS)", height=height)


def plot_cluster_distribution(
    summary_df: pd.DataFrame,
    chart_type: str = "pie",
    height: int = 390,
) -> go.Figure:
    """Donut/Pie or bar chart of district distribution across clusters."""
    color_map = dict(zip(summary_df["Cluster_Label"], summary_df["Color"]))
    if chart_type == "pie":
        fig = px.pie(
            summary_df,
            names="Cluster_Label",
            values="District_Count",
            color="Cluster_Label",
            color_discrete_map=color_map,
            hole=0.56,
        )
        fig.update_traces(textinfo="percent+value", textfont=dict(color="#FFFFFF", size=12))
        return _apply_theme(fig, "District Distribution by Talent-Potential Cluster", height=height)

    fig = px.bar(
        summary_df,
        x="Cluster_Label",
        y="District_Count",
        color="Cluster_Label",
        color_discrete_map=color_map,
        text="District_Count",
    )
    fig.update_traces(textposition="outside", textfont=dict(color="#E2E8F0"))
    fig.update_layout(showlegend=False)
    return _apply_theme(fig, "District Count per Cluster", height=height)


def plot_pca_scatter(
    clustered_df: pd.DataFrame,
    explained_var: List[float],
    color_map: Dict[int, str],
    height: int = 440,
) -> go.Figure:
    """2D PCA projection of districts colored by assigned K-Means cluster."""
    label_colors = {
        row["Cluster_Label"]: color_map[int(row["Cluster_ID"])]
        for _, row in clustered_df[["Cluster_ID", "Cluster_Label"]].drop_duplicates().iterrows()
    }
    hover_cols = [c for c in ["State", "Composite_Fitness_Score", "Historical_Selections", "Selection_Rate"] if c in clustered_df.columns]
    fig = px.scatter(
        clustered_df,
        x="PCA_1",
        y="PCA_2",
        color="Cluster_Label",
        color_discrete_map=label_colors,
        hover_name="District" if "District" in clustered_df.columns else None,
        hover_data=hover_cols,
        custom_data=["District", "State"] if {"District", "State"}.issubset(clustered_df.columns) else None,
        size="Composite_Fitness_Score" if "Composite_Fitness_Score" in clustered_df.columns else None,
        size_max=15,
    )
    fig.update_traces(marker=dict(line=dict(width=0.8, color="#070E1A")))
    var1 = explained_var[0] if len(explained_var) > 0 else 0
    var2 = explained_var[1] if len(explained_var) > 1 else 0
    fig.update_xaxes(title=f"Principal Component 1 ({var1:.1f}% variance)")
    fig.update_yaxes(title=f"Principal Component 2 ({var2:.1f}% variance)")
    return _apply_theme(fig, "PCA 2D Cluster Projection (Click a point to inspect)", height=height)


def plot_cluster_radar(
    centroids_orig: pd.DataFrame,
    feature_cols: List[str],
    color_map: Dict[int, str],
    height: int = 450,
) -> go.Figure:
    """Radar chart comparing cluster centroids across features (normalized for visual comparability)."""
    plot_cols = [c for c in FITNESS_SCORE_COLUMNS if c in feature_cols]
    if len(plot_cols) < 3:
        plot_cols = feature_cols[:8]

    fig = go.Figure()
    theta = [c.replace("_Test_Score", "").replace("_", " ") for c in plot_cols]
    theta_closed = theta + [theta[0]]

    mins = centroids_orig[plot_cols].min()
    maxs = centroids_orig[plot_cols].max()
    spans = (maxs - mins).replace(0, 1.0)

    for _, row in centroids_orig.iterrows():
        cid = int(row["Cluster_ID"])
        lbl = row["Cluster_Label"]
        raw_vals = [float(row[c]) for c in plot_cols]
        norm_vals = [((float(row[c]) - float(mins[c])) / float(spans[c])) * 80.0 + 20.0 for c in plot_cols]
        norm_closed = norm_vals + [norm_vals[0]]
        raw_closed = raw_vals + [raw_vals[0]]

        fig.add_trace(
            go.Scatterpolar(
                r=norm_closed,
                theta=theta_closed,
                fill="toself",
                name=f"C{cid}: {lbl}",
                line=dict(color=color_map.get(cid, "#3B82F6"), width=2.6),
                opacity=0.68,
                customdata=raw_closed,
                hovertemplate="%{theta}: <b>%{customdata:.2f}</b> (norm %{r:.0f})<extra>%{fullData.name}</extra>",
            )
        )

    fig.update_layout(
        polar=dict(
            bgcolor="#0B1324",
            radialaxis=dict(visible=True, range=[0, 105], tickfont=dict(size=9, color="#94A3B8"), gridcolor="#1E2E4A"),
            angularaxis=dict(gridcolor="#1E2E4A", tickfont=dict(color="#E2E8F0")),
        ),
    )
    return _apply_theme(fig, "Cluster Centroid Profile Comparison (Radar)", height=height)


def plot_state_cluster_stacked(clustered_df: pd.DataFrame, color_map: Dict[int, str], height: int = 450) -> go.Figure:
    """Stacked bar chart of cluster composition across states."""
    grp = clustered_df.groupby(["State", "Cluster_Label", "Cluster_ID"], as_index=False).size()
    grp = grp.rename(columns={"size": "Districts"})
    label_colors = {
        row["Cluster_Label"]: color_map[int(row["Cluster_ID"])]
        for _, row in grp[["Cluster_ID", "Cluster_Label"]].drop_duplicates().iterrows()
    }
    fig = px.bar(
        grp,
        x="State",
        y="Districts",
        color="Cluster_Label",
        color_discrete_map=label_colors,
        barmode="stack",
    )
    fig.update_xaxes(tickangle=-35)
    return _apply_theme(fig, "State-Wise Cluster Distribution", height=height)


def plot_fitness_vs_selection_scatter(df: pd.DataFrame, target_col: str = "Selection_Rate", height: int = 430) -> go.Figure:
    """Scatter plot comparing Composite Fitness Score against historical selection metrics."""
    color_col = "Cluster_Label" if "Cluster_Label" in df.columns else "State"
    color_discrete_map = CLUSTER_LABEL_COLORS if "Cluster_Label" in df.columns else None
    fig = px.scatter(
        df.dropna(subset=["Composite_Fitness_Score", target_col]),
        x="Composite_Fitness_Score",
        y=target_col,
        color=color_col,
        color_discrete_map=color_discrete_map,
        hover_name="District" if "District" in df.columns else None,
        hover_data=[c for c in ["State", "Historical_Selections", "Total_Participants"] if c in df.columns],
        trendline="ols" if color_discrete_map is None else None,
    )
    return _apply_theme(fig, f"Composite Fitness Score vs. {target_col.replace('_', ' ')}", height=height)


def plot_cluster_selection_comparison(cluster_val_df: pd.DataFrame, height: int = 400) -> go.Figure:
    """Bar chart comparing mean historical selection rates across clusters."""
    y_col = "Mean_Selection_Rate_Pct" if "Mean_Selection_Rate_Pct" in cluster_val_df.columns else "Mean_Selections"
    fig = px.bar(
        cluster_val_df,
        x="Cluster_Label",
        y=y_col,
        color="Cluster_Label",
        color_discrete_map=CLUSTER_LABEL_COLORS,
        text=y_col,
    )
    fig.update_traces(textposition="outside", textfont=dict(color="#E2E8F0"))
    fig.update_layout(showlegend=False)
    return _apply_theme(fig, f"Cluster-Wise {y_col.replace('_', ' ')}", height=height)


def _normalize_geo_name(name: str) -> str:
    """Normalize Indian state/district names for reliable GeoJSON matching."""
    s = str(name).strip().lower().replace("&", "and")
    aliases = {
        "nct of delhi": "delhi",
        "orissa": "odisha",
        "uttaranchal": "uttarakhand",
        "pondicherry": "puducherry",
        "jammu & kashmir": "jammu and kashmir",
        "andaman & nicobar island": "andaman and nicobar islands",
        "andaman & nicobar": "andaman and nicobar islands",
        "dadra and nagar haveli and daman and diu": "dadra and nagar haveli",
        "bangalore urban": "bengaluru urban",
        "mysore": "mysuru",
        "belgaum": "belagavi",
        "allahabad": "prayagraj",
        "gurgaon": "gurugram",
        "ahmedabad": "ahmadabad",
        "darjeeling": "darjiling",
        "dehradun": "dehra dun",
        "east singhbhum": "purbi singhbhum",
        "gadchiroli": "garhchiroli",
        "howrah": "haora",
        "jhunjhunu": "jhunjhunun",
        "kutch": "kachchh",
        "mahabubnagar": "mahbubnagar",
        "imphal west": "west imphal",
        "kamrup metropolitan": "kamrup",
        "dang": "the dangs",
        "dhubri": "dhuburi",
    }
    return aliases.get(s, s)


def detect_geojson_name_property(geojson: Dict[str, Any], target_names: List[str]) -> Optional[str]:
    """Find the GeoJSON feature property key whose values best match dataset state/district names."""
    features = geojson.get("features", [])
    if not features:
        return None
    norm_targets = {_normalize_geo_name(n) for n in target_names}
    props = features[0].get("properties", {})
    best_key = None
    best_hits = -1
    for key in props.keys():
        vals = {_normalize_geo_name(f.get("properties", {}).get(key, "")) for f in features}
        hits = len(norm_targets.intersection(vals))
        if hits > best_hits:
            best_hits = hits
            best_key = key
    return best_key if best_hits > 0 else None


def load_geojson_data(allow_network_fetch: bool = False) -> Tuple[Optional[Dict[str, Any]], str, str]:
    """Load district or state GeoJSON locally (or optionally fetch official public GeoJSON).

    Prefers real District GeoJSON first, then real State GeoJSON. Never fabricates polygons.
    """
    if INDIA_DISTRICTS_GEOJSON_PATH.exists():
        try:
            data = json.loads(INDIA_DISTRICTS_GEOJSON_PATH.read_text(encoding="utf-8"))
            return data, "district", f"Loaded local India District GeoJSON ({INDIA_DISTRICTS_GEOJSON_PATH.name})."
        except Exception as exc:
            return None, "none", f"District GeoJSON could not be parsed: {exc}"

    if INDIA_STATES_GEOJSON_PATH.exists():
        try:
            data = json.loads(INDIA_STATES_GEOJSON_PATH.read_text(encoding="utf-8"))
            return data, "state", f"Loaded cached India State GeoJSON ({INDIA_STATES_GEOJSON_PATH.name})."
        except Exception as exc:
            return None, "none", f"State GeoJSON could not be parsed: {exc}"

    if allow_network_fetch:
        for url in PUBLIC_INDIA_DISTRICTS_GEOJSON_URLS:
            try:
                resp = requests.get(url, timeout=8)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and data.get("features"):
                        INDIA_DISTRICTS_GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
                        INDIA_DISTRICTS_GEOJSON_PATH.write_text(json.dumps(data), encoding="utf-8")
                        return data, "district", "Fetched and cached public India Districts GeoJSON."
            except Exception:
                continue

        for url in PUBLIC_INDIA_STATES_GEOJSON_URLS:
            try:
                resp = requests.get(url, timeout=8)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and data.get("features"):
                        INDIA_STATES_GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
                        INDIA_STATES_GEOJSON_PATH.write_text(json.dumps(data), encoding="utf-8")
                        return data, "state", "Fetched and cached public India States GeoJSON."
            except Exception:
                continue
        return None, "none", "Unable to download public India GeoJSON (offline or timed out)."

    return (
        None,
        "none",
        "No local India district or state GeoJSON file is present yet.",
    )


def plot_india_district_choropleth(
    df: pd.DataFrame,
    geojson: Dict[str, Any],
    view_mode: str = "cluster",
    height: int = 560,
) -> Optional[go.Figure]:
    """Render an India District-level Choropleth Map using real District GeoJSON boundaries."""
    dist_prop = detect_geojson_name_property(geojson, df["District"].dropna().unique().tolist())
    if not dist_prop:
        return None

    norm_lookup = {
        _normalize_geo_name(f.get("properties", {}).get(dist_prop, "")): f.get("properties", {}).get(dist_prop)
        for f in geojson.get("features", [])
        if f.get("properties", {}).get(dist_prop)
    }

    m_df = df.copy()
    m_df["_geo_dist"] = m_df["District"].apply(lambda d: norm_lookup.get(_normalize_geo_name(d)))
    mapped = m_df.dropna(subset=["_geo_dist"]).copy()
    if mapped.empty:
        return None

    hover_cols = [c for c in ["State", "Composite_Fitness_Score", "Cluster_Label", "Historical_Selections", "Selection_Rate"] if c in mapped.columns]
    if view_mode == "cluster" and "Cluster_Label" in mapped.columns:
        fig = px.choropleth(
            mapped,
            geojson=geojson,
            locations="_geo_dist",
            featureidkey=f"properties.{dist_prop}",
            color="Cluster_Label",
            color_discrete_map=CLUSTER_LABEL_COLORS,
            hover_name="District",
            hover_data=hover_cols,
            custom_data=["District", "State"],
        )
        title = "India District-Level Talent-Density Cluster Map"
    else:
        fig = px.choropleth(
            mapped,
            geojson=geojson,
            locations="_geo_dist",
            featureidkey=f"properties.{dist_prop}",
            color="Composite_Fitness_Score",
            color_continuous_scale=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"],
            hover_name="District",
            hover_data=hover_cols,
            custom_data=["District", "State"],
        )
        title = "India District-Level Composite Fitness Score Map"

    fig.update_geos(fitbounds="locations", visible=False, bgcolor="#070E1A", subunitcolor="#1E2E4A")
    fig.update_traces(marker_line_color="#070E1A", marker_line_width=0.6)
    return _apply_theme(fig, title, height=height)


def plot_india_state_choropleth(
    df: pd.DataFrame,
    geojson: Dict[str, Any],
    view_mode: str = "fitness",
    height: int = 540,
) -> Optional[go.Figure]:
    """Render an India State-level Choropleth Map using real GeoJSON boundaries."""
    prop_key = detect_geojson_name_property(geojson, df["State"].dropna().unique().tolist())
    if not prop_key:
        return None

    geo_name_lookup = {}
    for feat in geojson.get("features", []):
        raw_val = feat.get("properties", {}).get(prop_key)
        if raw_val is not None:
            geo_name_lookup[_normalize_geo_name(raw_val)] = raw_val

    agg_dict: Dict[str, Any] = {"District": "count"}
    if "Composite_Fitness_Score" in df.columns:
        agg_dict["Composite_Fitness_Score"] = "mean"
    if "Historical_Selections" in df.columns:
        agg_dict["Historical_Selections"] = "sum"
    if "Total_Participants" in df.columns:
        agg_dict["Total_Participants"] = "sum"

    state_agg = df.groupby("State", as_index=False).agg(agg_dict)
    state_agg = state_agg.rename(columns={"District": "District_Count"})
    if "Composite_Fitness_Score" in state_agg.columns:
        state_agg["Composite_Fitness_Score"] = state_agg["Composite_Fitness_Score"].round(2)

    if "Cluster_Label" in df.columns:
        dom_cluster = (
            df.groupby("State")["Cluster_Label"]
            .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else "N/A")
            .reset_index()
            .rename(columns={"Cluster_Label": "Dominant_Cluster"})
        )
        state_agg = state_agg.merge(dom_cluster, on="State", how="left")

    state_agg["_geo_key"] = state_agg["State"].apply(lambda s: geo_name_lookup.get(_normalize_geo_name(s)))
    mapped = state_agg.dropna(subset=["_geo_key"]).copy()
    if mapped.empty:
        return None

    featureidkey = f"properties.{prop_key}"
    hover_cols = [c for c in ["District_Count", "Composite_Fitness_Score", "Dominant_Cluster", "Historical_Selections", "Total_Participants"] if c in mapped.columns]

    if view_mode == "cluster" and "Dominant_Cluster" in mapped.columns:
        fig = px.choropleth(
            mapped,
            geojson=geojson,
            locations="_geo_key",
            featureidkey=featureidkey,
            color="Dominant_Cluster",
            color_discrete_map=CLUSTER_LABEL_COLORS,
            hover_name="State",
            hover_data=hover_cols,
            custom_data=["State"],
        )
        title = "India State-Level Dominant Talent-Density Cluster Map"
    else:
        color_col = "Composite_Fitness_Score" if "Composite_Fitness_Score" in mapped.columns else "District_Count"
        fig = px.choropleth(
            mapped,
            geojson=geojson,
            locations="_geo_key",
            featureidkey=featureidkey,
            color=color_col,
            color_continuous_scale=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"],
            hover_name="State",
            hover_data=hover_cols,
            custom_data=["State"],
        )
        title = "India State-Level Average Composite Fitness Performance"

    fig.update_geos(fitbounds="locations", visible=False, bgcolor="#070E1A")
    fig.update_traces(marker_line_color="#070E1A", marker_line_width=0.9)
    return _apply_theme(fig, title, height=height)


def plot_state_district_sunburst(df: pd.DataFrame, height: int = 500) -> go.Figure:
    """Interactive hierarchical Sunburst (India -> State -> Cluster/Tier -> District)."""
    work = df.copy()
    if "Cluster_Label" in work.columns:
        group_col = "Cluster_Label"
        color_map = CLUSTER_LABEL_COLORS
    else:
        work["Performance_Tier"] = pd.qcut(
            work["Composite_Fitness_Score"],
            q=min(3, work["Composite_Fitness_Score"].nunique()),
            labels=["Emerging", "Moderate", "High"][: min(3, work["Composite_Fitness_Score"].nunique())],
        ).astype(str)
        group_col = "Performance_Tier"
        color_map = {"High": "#10B981", "Moderate": "#3B82F6", "Emerging": "#F59E0B"}

    val_col = "Total_Participants" if "Total_Participants" in work.columns else "Composite_Fitness_Score"
    fig = px.sunburst(
        work,
        path=["State", group_col, "District"],
        values=val_col,
        color=group_col,
        color_discrete_map=color_map,
        hover_data=[c for c in ["Composite_Fitness_Score", "Historical_Selections"] if c in work.columns],
    )
    return _apply_theme(fig, "India Interactive State → Cluster → District Explorer", height=height)
