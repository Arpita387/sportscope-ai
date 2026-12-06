"""Historical validation module comparing cluster assignments with historical sports selections."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from utils.constants import FITNESS_SCORE_COLUMNS


def check_historical_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect whether historical sports selection data is available and valid."""
    has_counts = "Historical_Selections" in df.columns and pd.to_numeric(
        df["Historical_Selections"], errors="coerce"
    ).notna().any()
    has_rate = "Selection_Rate" in df.columns and pd.to_numeric(
        df["Selection_Rate"], errors="coerce"
    ).notna().any()

    return {
        "has_historical_selections": bool(has_counts),
        "has_selection_rate": bool(has_rate),
        "is_available": bool(has_counts or has_rate),
    }


def compute_historical_validation(clustered_df: pd.DataFrame) -> Dict[str, Any]:
    """Validate clustering outcomes against historical state-level sports selection data.

    Never fabricates validation metrics when historical columns are missing.
    """
    status = check_historical_columns(clustered_df)
    if not status["is_available"]:
        return {
            "available": False,
            "reason": "Historical selection columns ('Historical_Selections' or 'Selection_Rate') are missing.",
        }

    df = clustered_df.copy()
    for col in ("Historical_Selections", "Selection_Rate", "Composite_Fitness_Score", "Total_Participants"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Derive Selection_Rate only if Historical_Selections & Total_Participants exist and Selection_Rate is absent
    derived_rate_note = None
    if "Selection_Rate" not in df.columns and {"Historical_Selections", "Total_Participants"}.issubset(df.columns):
        valid_p = df["Total_Participants"] > 0
        df.loc[valid_p, "Selection_Rate"] = (
            (df.loc[valid_p, "Historical_Selections"] / df.loc[valid_p, "Total_Participants"]) * 100.0
        ).round(2)
        derived_rate_note = "Selection_Rate (%) was computed from Historical_Selections / Total_Participants."

    # 1. Correlation Analysis (Pearson & Spearman)
    target_col = "Selection_Rate" if "Selection_Rate" in df.columns else "Historical_Selections"
    avail_fitness = [c for c in FITNESS_SCORE_COLUMNS if c in df.columns]
    corr_cols = (["Composite_Fitness_Score"] if "Composite_Fitness_Score" in df.columns else []) + avail_fitness

    corr_rows: List[Dict[str, Any]] = []
    for feat in corr_cols:
        sub = df[[feat, target_col]].dropna()
        if len(sub) >= 3 and sub[feat].nunique() > 1 and sub[target_col].nunique() > 1:
            pr, pp = pearsonr(sub[feat], sub[target_col])
            sr, sp = spearmanr(sub[feat], sub[target_col])
            corr_rows.append(
                {
                    "Fitness_Indicator": feat.replace("_", " "),
                    "Target": target_col.replace("_", " "),
                    "N": int(len(sub)),
                    "Pearson_r": round(float(pr), 4),
                    "Pearson_p": round(float(pp), 4),
                    "Spearman_rho": round(float(sr), 4),
                    "Spearman_p": round(float(sp), 4),
                }
            )
    corr_df = pd.DataFrame(corr_rows)

    # 2. Cluster-wise Selection Distribution & Concentration
    cluster_summary_rows: List[Dict[str, Any]] = []
    total_sel = float(df["Historical_Selections"].sum()) if "Historical_Selections" in df.columns else None

    if "Cluster_Label" in df.columns:
        for (cid, lbl), grp in df.groupby(["Cluster_ID", "Cluster_Label"], sort=False):
            entry: Dict[str, Any] = {
                "Cluster_ID": int(cid),
                "Cluster_Label": lbl,
                "Districts": int(len(grp)),
            }
            if "Composite_Fitness_Score" in grp.columns:
                entry["Mean_Fitness_Score"] = round(float(grp["Composite_Fitness_Score"].mean()), 2)
            if "Historical_Selections" in grp.columns:
                csum = int(grp["Historical_Selections"].sum())
                entry["Total_Selections"] = csum
                entry["Mean_Selections"] = round(float(grp["Historical_Selections"].mean()), 1)
                entry["Selection_Share_Pct"] = round((csum / total_sel) * 100.0, 1) if total_sel and total_sel > 0 else 0.0
            if "Selection_Rate" in grp.columns:
                entry["Mean_Selection_Rate_Pct"] = round(float(grp["Selection_Rate"].mean()), 2)
                entry["Median_Selection_Rate_Pct"] = round(float(grp["Selection_Rate"].median()), 2)
            cluster_summary_rows.append(entry)

    cluster_val_df = pd.DataFrame(cluster_summary_rows)
    if not cluster_val_df.empty and "Mean_Fitness_Score" in cluster_val_df.columns:
        cluster_val_df = cluster_val_df.sort_values("Mean_Fitness_Score", ascending=False).reset_index(drop=True)

    # 3. State-wise Historical Selection Summary
    state_agg: Dict[str, Any] = {"District": "count"}
    if "Composite_Fitness_Score" in df.columns:
        state_agg["Composite_Fitness_Score"] = "mean"
    if "Historical_Selections" in df.columns:
        state_agg["Historical_Selections"] = "sum"
    if "Selection_Rate" in df.columns:
        state_agg["Selection_Rate"] = "mean"

    state_val_df = df.groupby("State", as_index=False).agg(state_agg)
    state_val_df = state_val_df.rename(
        columns={
            "District": "Districts",
            "Composite_Fitness_Score": "Mean_Fitness_Score",
            "Historical_Selections": "Total_Selections",
            "Selection_Rate": "Mean_Selection_Rate_Pct",
        }
    )
    for col in ("Mean_Fitness_Score", "Mean_Selection_Rate_Pct"):
        if col in state_val_df.columns:
            state_val_df[col] = state_val_df[col].round(2)

    # 4. Identify High Fitness Potential + Lower Historical Selection Districts (Priority Scouting Candidates)
    under_represented_df = pd.DataFrame()
    if {"Composite_Fitness_Score", target_col}.issubset(df.columns):
        fit_med = float(df["Composite_Fitness_Score"].median())
        sel_med = float(df[target_col].median())
        cand = df[
            (df["Composite_Fitness_Score"] >= fit_med) & (df[target_col] < sel_med)
        ].copy()
        if "Cluster_Label" in cand.columns:
            cand = cand[
                cand["Cluster_Label"].str.contains("High|Moderate|Emerging", case=False, na=False)
            ]
        cols_keep = [
            c
            for c in [
                "District",
                "State",
                "Cluster_Label",
                "Composite_Fitness_Score",
                "Historical_Selections",
                "Selection_Rate",
            ]
            if c in cand.columns
        ]
        under_represented_df = (
            cand[cols_keep]
            .sort_values(["Composite_Fitness_Score", target_col], ascending=[False, True])
            .reset_index(drop=True)
        )

    # 5. Optional Reference Label Consistency (only if a genuine external categorical column exists)
    ref_metrics = None
    for ref_col in ("Reference_Category", "Actual_Tier", "Selection_Tier"):
        if ref_col in df.columns and df[ref_col].dropna().nunique() >= 2 and "Cluster_Label" in df.columns:
            ct = pd.crosstab(df[ref_col], df["Cluster_Label"])
            ref_metrics = {
                "reference_column": ref_col,
                "crosstab": ct,
            }
            break

    limitations = [
        "Historical selection counts are influenced by coaching infrastructure, trial accessibility, and administrative reach — not athletic fitness alone.",
        "K-Means clustering is unsupervised and groups districts by fitness and demographic similarity; it does NOT directly predict individual or district selection outcomes.",
        "District-level averages can mask intra-district variations across age brackets, genders, or specific sports disciplines.",
        "If demonstration data is loaded, historical selection figures are synthetic and do not represent official state sports authority selections.",
    ]

    return {
        "available": True,
        "target_col": target_col,
        "derived_rate_note": derived_rate_note,
        "corr_df": corr_df,
        "cluster_val_df": cluster_val_df,
        "state_val_df": state_val_df,
        "under_represented_df": under_represented_df,
        "reference_metrics": ref_metrics,
        "limitations": limitations,
    }
