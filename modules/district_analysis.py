"""Data-driven district-level profiling and comparison engine."""

from typing import Any, Dict, List, Optional

import pandas as pd

from utils.constants import CLUSTER_LABEL_DESCRIPTIONS, FITNESS_SCORE_COLUMNS


def build_district_profile(
    df: pd.DataFrame,
    state_name: str,
    district_name: str,
) -> Dict[str, Any]:
    """Compute exact district statistics, state/national benchmarks, and factual insights."""
    sub = df[(df["State"] == state_name) & (df["District"] == district_name)]
    if sub.empty:
        raise ValueError(f"District '{district_name}' in state '{state_name}' not found in dataset.")

    row = sub.iloc[0]
    state_df = df[df["State"] == state_name]

    avail_fitness = [c for c in FITNESS_SCORE_COLUMNS if c in df.columns]
    comparison_rows: List[Dict[str, Any]] = []

    for col in avail_fitness + (["Composite_Fitness_Score"] if "Composite_Fitness_Score" in df.columns else []):
        d_val = pd.to_numeric(row.get(col), errors="coerce")
        s_avg = pd.to_numeric(state_df[col], errors="coerce").mean()
        n_avg = pd.to_numeric(df[col], errors="coerce").mean()
        if pd.notna(d_val):
            comparison_rows.append(
                {
                    "Parameter": col.replace("_Test_Score", "").replace("_", " "),
                    "Column": col,
                    "District_Score": round(float(d_val), 2),
                    "State_Average": round(float(s_avg), 2) if pd.notna(s_avg) else None,
                    "National_Average": round(float(n_avg), 2) if pd.notna(n_avg) else None,
                    "Vs_State": round(float(d_val - s_avg), 2) if pd.notna(s_avg) else None,
                    "Vs_National": round(float(d_val - n_avg), 2) if pd.notna(n_avg) else None,
                }
            )

    comp_df = pd.DataFrame(comparison_rows)

    # Ranks
    nat_rank, nat_total, state_rank, state_total = None, len(df), None, len(state_df)
    if "Composite_Fitness_Score" in df.columns and pd.notna(row.get("Composite_Fitness_Score")):
        nat_sorted = df["Composite_Fitness_Score"].rank(ascending=False, method="min")
        nat_rank = int(nat_sorted.loc[sub.index[0]])
        state_sorted = state_df["Composite_Fitness_Score"].rank(ascending=False, method="min")
        state_rank = int(state_sorted.loc[sub.index[0]])

    # Cluster metadata
    cluster_id = int(row["Cluster_ID"]) if "Cluster_ID" in row.index and pd.notna(row["Cluster_ID"]) else None
    cluster_label = str(row["Cluster_Label"]) if "Cluster_Label" in row.index and pd.notna(row["Cluster_Label"]) else None
    cluster_desc = CLUSTER_LABEL_DESCRIPTIONS.get(cluster_label, "") if cluster_label else ""

    # Generate factual observations strictly from computed values
    observations: List[str] = []
    fit_only = comp_df[comp_df["Column"].isin(avail_fitness)]
    if not fit_only.empty:
        best_param = fit_only.loc[fit_only["District_Score"].idxmax()]
        weak_param = fit_only.loc[fit_only["District_Score"].idxmin()]
        observations.append(
            f"{district_name} records its highest fitness-test score in **{best_param['Parameter']}** "
            f"({best_param['District_Score']:.1f}) and its lowest score in **{weak_param['Parameter']}** "
            f"({weak_param['District_Score']:.1f})."
        )

        above_state = fit_only[fit_only["Vs_State"] > 0]
        below_state = fit_only[fit_only["Vs_State"] < 0]
        if not above_state.empty and not below_state.empty:
            top_vs_state = above_state.loc[above_state["Vs_State"].idxmax()]
            low_vs_state = below_state.loc[below_state["Vs_State"].idxmin()]
            observations.append(
                f"{district_name} performs above the {state_name} state average in "
                f"**{top_vs_state['Parameter']}** ({top_vs_state['District_Score']:.1f} vs. state avg "
                f"{top_vs_state['State_Average']:.1f}), while scoring relatively lower in "
                f"**{low_vs_state['Parameter']}** ({low_vs_state['District_Score']:.1f} vs. state avg "
                f"{low_vs_state['State_Average']:.1f})."
            )
        elif len(above_state) == len(fit_only):
            observations.append(
                f"{district_name} outperforms the {state_name} state average across all {len(fit_only)} measured fitness parameters."
            )
        elif len(below_state) == len(fit_only):
            observations.append(
                f"{district_name} currently trails the {state_name} state average across all {len(fit_only)} measured fitness parameters."
            )

    if cluster_label:
        observations.append(
            f"K-Means clustering places {district_name} in **{cluster_label}** (Cluster {cluster_id}), "
            "a fitness-based potential indicator computed relative to all analyzed districts."
        )

    if "Selection_Rate" in row.index and pd.notna(row.get("Selection_Rate")) and "Composite_Fitness_Score" in df.columns:
        nat_sel_med = float(pd.to_numeric(df["Selection_Rate"], errors="coerce").median())
        nat_fit_med = float(pd.to_numeric(df["Composite_Fitness_Score"], errors="coerce").median())
        d_sel = float(row["Selection_Rate"])
        d_fit = float(row["Composite_Fitness_Score"])
        if d_fit >= nat_fit_med and d_sel < nat_sel_med:
            observations.append(
                f"With a Composite Fitness Score of **{d_fit:.1f}** (above national median {nat_fit_med:.1f}) "
                f"and a historical selection rate of **{d_sel:.2f}%** (below national median {nat_sel_med:.2f}%), "
                f"{district_name} stands out as a candidate for expanded talent-scouting assessment."
            )
        else:
            observations.append(
                f"Historical records show **{int(row.get('Historical_Selections', 0))}** selections "
                f"(selection rate **{d_sel:.2f}%** vs. national median {nat_sel_med:.2f}%)."
            )

    if {"Male_Participants", "Female_Participants", "Total_Participants"}.issubset(row.index):
        tot = float(row["Total_Participants"] or 0)
        fem = float(row["Female_Participants"] or 0)
        if tot > 0:
            fem_pct = (fem / tot) * 100.0
            observations.append(
                f"Participation breakdown includes **{fem_pct:.1f}%** female participants "
                f"({int(fem):,} of {int(tot):,} total assessed participants)."
            )

    return {
        "row": row.to_dict(),
        "comparison_df": comp_df,
        "nat_rank": nat_rank,
        "nat_total": nat_total,
        "state_rank": state_rank,
        "state_total": state_total,
        "cluster_id": cluster_id,
        "cluster_label": cluster_label,
        "cluster_desc": cluster_desc,
        "observations": observations,
    }
