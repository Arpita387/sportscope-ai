"""Machine learning module: K-Means clustering, StandardScaler, Elbow, Silhouette, and PCA."""

import os
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import MDS
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

from utils.constants import CLUSTER_LABEL_COLORS, FITNESS_SCORE_COLUMNS


def _assign_cluster_labels(
    centroids_z: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[Dict[int, str], Dict[int, str], Dict[int, float]]:
    """Assign meaningful labels to clusters based on actual standardized fitness centroids.

    Labels are ranked purely from actual cluster centroid fitness profiles, never arbitrary cluster IDs.
    """
    fitness_in_features = [c for c in FITNESS_SCORE_COLUMNS if c in feature_cols]
    score_cols = fitness_in_features if fitness_in_features else feature_cols

    cluster_scores = centroids_z[score_cols].mean(axis=1).to_dict()
    sorted_clusters = sorted(cluster_scores.keys(), key=lambda cid: cluster_scores[cid], reverse=True)

    k = len(sorted_clusters)
    if k == 4:
        ordered_names = [
            "High Talent-Density Potential",
            "Moderate Talent-Density Potential",
            "Emerging Talent Potential",
            "Development Priority",
        ]
    elif k == 3:
        ordered_names = [
            "High Talent-Density Potential",
            "Moderate Talent-Density Potential",
            "Development Priority",
        ]
    elif k == 2:
        ordered_names = [
            "High Talent-Density Potential",
            "Development Priority",
        ]
    else:
        ordered_names = []
        for idx in range(k):
            if idx == 0:
                ordered_names.append("High Talent-Density Potential")
            elif idx == k - 1:
                ordered_names.append("Development Priority")
            elif idx <= (k - 1) / 2:
                ordered_names.append(
                    "Moderate Talent-Density Potential" if k <= 5 else f"Moderate Talent-Density Potential (Tier {idx})"
                )
            else:
                ordered_names.append(
                    "Emerging Talent Potential" if k <= 5 else f"Emerging Talent Potential (Tier {idx})"
                )

    palette_fallback = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444", "#8B5CF6", "#06B6D4", "#EC4899", "#64748B"]
    label_map: Dict[int, str] = {}
    color_map: Dict[int, str] = {}
    for rank, cid in enumerate(sorted_clusters):
        lbl = ordered_names[rank]
        label_map[cid] = lbl
        base_color = CLUSTER_LABEL_COLORS.get(lbl)
        if base_color is None:
            if "High" in lbl:
                base_color = "#10B981"
            elif "Moderate" in lbl:
                base_color = "#3B82F6"
            elif "Emerging" in lbl:
                base_color = "#F59E0B"
            elif "Development" in lbl:
                base_color = "#EF4444"
            else:
                base_color = palette_fallback[rank % len(palette_fallback)]
        color_map[cid] = base_color

    return label_map, color_map, cluster_scores


def evaluate_k_range(
    df: pd.DataFrame,
    feature_cols: List[str],
    k_min: int = 2,
    k_max: int = 8,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compute Elbow (inertia) and Silhouette scores across a range of cluster counts."""
    if not feature_cols:
        raise ValueError("Please select at least one numerical feature for clustering.")

    clean_df = df[feature_cols].apply(pd.to_numeric, errors="coerce").dropna()
    n_samples = len(clean_df)
    if n_samples < 3:
        raise ValueError("At least 3 complete rows are required to evaluate clusters.")

    effective_max = min(k_max, n_samples - 1)
    effective_min = max(2, min(k_min, effective_max))
    if effective_max < 2:
        raise ValueError("Not enough complete districts to evaluate multiple clusters.")

    scaler = StandardScaler()
    scaled_X = scaler.fit_transform(clean_df.values)

    k_values = list(range(effective_min, effective_max + 1))
    inertias: List[float] = []
    silhouettes: List[float] = []

    for k in k_values:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = model.fit_predict(scaled_X)
        inertias.append(float(model.inertia_))
        if len(set(labels)) > 1:
            silhouettes.append(float(silhouette_score(scaled_X, labels)))
        else:
            silhouettes.append(0.0)

    # Elbow point via maximum perpendicular distance from line connecting first & last points
    elbow_k = k_values[0]
    if len(k_values) >= 3:
        p1 = np.array([k_values[0], inertias[0]], dtype=float)
        p2 = np.array([k_values[-1], inertias[-1]], dtype=float)
        line_vec = p2 - p1
        norm = np.linalg.norm(line_vec)
        if norm > 0:
            distances = []
            for k_val, iner in zip(k_values, inertias):
                p = np.array([k_val, iner], dtype=float)
                dist = np.abs(np.cross(line_vec, p1 - p)) / norm
                distances.append(dist)
            elbow_k = k_values[int(np.argmax(distances))]

    best_sil_idx = int(np.argmax(silhouettes))
    best_silhouette_k = k_values[best_sil_idx]

    # Prefer a practical segmentation (3-5) if silhouette is within 0.03 of max, else best silhouette
    recommended_k = best_silhouette_k
    mid_candidates = [(k, s) for k, s in zip(k_values, silhouettes) if 3 <= k <= 5]
    if mid_candidates:
        best_mid_k, best_mid_s = max(mid_candidates, key=lambda x: x[1])
        if silhouettes[best_sil_idx] - best_mid_s <= 0.03:
            recommended_k = best_mid_k

    metrics_df = pd.DataFrame(
        {
            "k": k_values,
            "Inertia": [round(v, 2) for v in inertias],
            "Silhouette_Score": [round(v, 4) for v in silhouettes],
        }
    )

    return {
        "metrics_df": metrics_df,
        "recommended_k": int(recommended_k),
        "best_silhouette_k": int(best_silhouette_k),
        "elbow_k": int(elbow_k),
        "n_valid_samples": int(n_samples),
        "excluded_rows": int(len(df) - n_samples),
    }


def run_kmeans_pipeline(
    df: pd.DataFrame,
    feature_cols: List[str],
    n_clusters: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Execute the full StandardScaler -> KMeans -> PCA -> Cluster Interpretation pipeline."""
    if not feature_cols:
        raise ValueError("At least one numerical feature must be selected for K-Means.")

    work_df = df.copy()
    numeric_block = work_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = numeric_block.notna().all(axis=1)
    excluded_df = work_df.loc[~valid_mask].copy()
    valid_df = work_df.loc[valid_mask].copy().reset_index(drop=True)

    if len(valid_df) < n_clusters:
        raise ValueError(
            f"Only {len(valid_df)} complete rows are available, which is fewer than n_clusters={n_clusters}. "
            "Handle missing values in Data Management or reduce the number of clusters."
        )

    X_raw = valid_df[feature_cols].apply(pd.to_numeric, errors="coerce").values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    kmeans = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10, random_state=random_state)
    cluster_ids = kmeans.fit_predict(X_scaled)

    sil = float(silhouette_score(X_scaled, cluster_ids)) if len(set(cluster_ids)) > 1 else 0.0
    sample_sil = silhouette_samples(X_scaled, cluster_ids) if len(set(cluster_ids)) > 1 else np.zeros(len(cluster_ids))
    inertia = float(kmeans.inertia_)

    # 2D PCA projection for visualization
    if len(feature_cols) >= 2:
        pca = PCA(n_components=2, random_state=random_state)
        pca_coords = pca.fit_transform(X_scaled)
        explained_var = [float(v) for v in pca.explained_variance_ratio_]
    else:
        pca_coords = np.column_stack([X_scaled[:, 0], np.zeros(len(X_scaled))])
        explained_var = [1.0, 0.0]

    # Intercluster Distance Map (MDS 2D on cluster centers)
    if n_clusters >= 3 and len(feature_cols) >= 2:
        try:
            mds = MDS(n_components=2, random_state=random_state, n_init=4, max_iter=300, init="random")
            center_coords = mds.fit_transform(kmeans.cluster_centers_)
        except Exception:
            center_coords = PCA(n_components=2, random_state=random_state).fit_transform(kmeans.cluster_centers_)
    elif len(feature_cols) >= 2:
        center_coords = PCA(n_components=2, random_state=random_state).fit_transform(kmeans.cluster_centers_)
    else:
        center_coords = np.column_stack([kmeans.cluster_centers_[:, 0], np.zeros(n_clusters)])

    # Centroids in z-score and original scale
    centroids_z_df = pd.DataFrame(kmeans.cluster_centers_, columns=feature_cols)
    centroids_orig_df = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=feature_cols,
    )

    label_map, color_map, fitness_z_scores = _assign_cluster_labels(centroids_z_df, feature_cols)

    valid_df["Cluster_ID"] = cluster_ids
    valid_df["Cluster_Label"] = valid_df["Cluster_ID"].map(label_map)
    valid_df["Cluster_Color"] = valid_df["Cluster_ID"].map(color_map)
    valid_df["Sample_Silhouette"] = np.round(sample_sil, 4)
    valid_df["PCA_1"] = np.round(pca_coords[:, 0], 4)
    valid_df["PCA_2"] = np.round(pca_coords[:, 1], 4)

    # Ensure Composite_Fitness_Score exists
    avail_fit = [c for c in FITNESS_SCORE_COLUMNS if c in valid_df.columns]
    if "Composite_Fitness_Score" not in valid_df.columns and avail_fit:
        valid_df["Composite_Fitness_Score"] = valid_df[avail_fit].mean(axis=1).round(2)

    # Build cluster summary table
    summary_rows: List[Dict[str, Any]] = []
    for cid in sorted(label_map.keys(), key=lambda c: fitness_z_scores[c], reverse=True):
        sub = valid_df[valid_df["Cluster_ID"] == cid]
        row: Dict[str, Any] = {
            "Cluster_ID": int(cid),
            "Cluster_Label": label_map[cid],
            "Color": color_map[cid],
            "District_Count": int(len(sub)),
            "Share_Pct": round((len(sub) / len(valid_df)) * 100.0, 1),
            "Fitness_Z_Index": round(float(fitness_z_scores[cid]), 3),
        }
        if "Composite_Fitness_Score" in sub.columns:
            row["Avg_Composite_Fitness"] = round(float(sub["Composite_Fitness_Score"].mean()), 2)
        if "Total_Participants" in sub.columns:
            row["Total_Participants"] = int(sub["Total_Participants"].sum())
        if "Historical_Selections" in sub.columns:
            row["Total_Historical_Selections"] = int(sub["Historical_Selections"].sum())
        if "Selection_Rate" in sub.columns:
            row["Avg_Selection_Rate"] = round(float(sub["Selection_Rate"].mean()), 2)

        for feat in feature_cols:
            row[f"Mean_{feat}"] = round(float(sub[feat].mean()), 2)

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    centroids_orig_df.insert(0, "Cluster_ID", range(n_clusters))
    centroids_orig_df.insert(1, "Cluster_Label", [label_map[i] for i in range(n_clusters)])
    centroids_z_df.insert(0, "Cluster_ID", range(n_clusters))
    centroids_z_df.insert(1, "Cluster_Label", [label_map[i] for i in range(n_clusters)])

    # Generate factual interpretations
    insights = _generate_cluster_insights(valid_df, summary_df, centroids_z_df, feature_cols)

    # Intercluster Distance Map dataframe
    intercluster_rows = []
    for cid in range(n_clusters):
        cnt = int((valid_df["Cluster_ID"] == cid).sum())
        intercluster_rows.append(
            {
                "Cluster_ID": cid,
                "Cluster_Label": label_map[cid],
                "Color": color_map[cid],
                "Membership": cnt,
                "MDS_1": round(float(center_coords[cid, 0]), 4),
                "MDS_2": round(float(center_coords[cid, 1]), 4),
            }
        )
    intercluster_df = pd.DataFrame(intercluster_rows)

    return {
        "clustered_df": valid_df,
        "excluded_df": excluded_df,
        "summary_df": summary_df,
        "intercluster_df": intercluster_df,
        "centroids_orig": centroids_orig_df.round(2),
        "centroids_z": centroids_z_df.round(3),
        "label_map": label_map,
        "color_map": color_map,
        "feature_cols": feature_cols,
        "n_clusters": int(n_clusters),
        "silhouette_score": round(sil, 4),
        "inertia": round(inertia, 2),
        "pca_explained_variance": [round(v * 100, 2) for v in explained_var],
        "insights": insights,
    }


def _generate_cluster_insights(
    clustered_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    centroids_z: pd.DataFrame,
    feature_cols: List[str],
) -> List[str]:
    """Generate factual, data-backed interpretations of each cluster."""
    insights: List[str] = []
    fitness_feats = [c for c in FITNESS_SCORE_COLUMNS if c in feature_cols] or feature_cols

    for _, row in summary_df.iterrows():
        cid = int(row["Cluster_ID"])
        lbl = row["Cluster_Label"]
        count = int(row["District_Count"])
        share = row["Share_Pct"]

        z_row = centroids_z[centroids_z["Cluster_ID"] == cid].iloc[0]
        feat_z = {f: float(z_row[f]) for f in fitness_feats}
        top_feat = max(feat_z, key=feat_z.get)
        low_feat = min(feat_z, key=feat_z.get)

        comp_str = (
            f"mean composite fitness score {row['Avg_Composite_Fitness']:.1f}"
            if "Avg_Composite_Fitness" in row
            else f"fitness z-index {row['Fitness_Z_Index']:+.2f}"
        )

        msg = (
            f"**Cluster {cid} — {lbl}** ({count} districts, {share}%): "
            f"Exhibits {comp_str}. Strongest relative indicator is **{top_feat.replace('_', ' ')}** "
            f"(z = {feat_z[top_feat]:+.2f}), while **{low_feat.replace('_', ' ')}** is relatively lowest "
            f"(z = {feat_z[low_feat]:+.2f}). Note: These reflect district-level fitness-based potential indicators."
        )
        insights.append(msg)

    return insights
