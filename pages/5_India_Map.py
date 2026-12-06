"""Page 5: India Talent-Density Map — Interactive Geographical Visualization & Explorer."""

import json
import pandas as pd
import streamlit as st

from modules.visualization import (
    detect_geojson_name_property,
    load_geojson_data,
    plot_india_district_choropleth,
    plot_india_state_choropleth,
    plot_state_district_sunburst,
    plot_state_performance_bar,
)
from utils.constants import CLUSTER_LABEL_COLORS, INDIA_DISTRICTS_GEOJSON_PATH, INDIA_STATES_GEOJSON_PATH
from utils.helpers import render_demo_notice_if_needed

st.title("India Talent-Density Map")
st.caption("Interactive India map showing talent-density clusters and composite fitness performance. Click a region or select any district to inspect.")

render_demo_notice_if_needed()

clust = st.session_state.get("clustering_result")
base_df = clust["clustered_df"].copy() if clust is not None else st.session_state["df_active"].copy()

# Legend Strip
st.markdown(
    """
    <div style="display:flex; flex-wrap:wrap; gap:10px; margin-bottom:1rem;">
        <span class="cluster-badge" style="background:#10B981;">High Talent-Density Potential</span>
        <span class="cluster-badge" style="background:#3B82F6;">Moderate Talent-Density Potential</span>
        <span class="cluster-badge" style="background:#F59E0B;">Emerging Talent Potential</span>
        <span class="cluster-badge" style="background:#EF4444;">Development Priority</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# Filters & View Mode
fc1, fc2, fc3 = st.columns([1.2, 1.2, 1.1])
with fc1:
    states = sorted(base_df["State"].dropna().astype(str).unique().tolist())
    sel_states = st.multiselect("Filter by State", options=states, default=[])
with fc2:
    if "Cluster_Label" in base_df.columns:
        clusters = sorted(base_df["Cluster_Label"].dropna().astype(str).unique().tolist())
        sel_clusters = st.multiselect("Filter by Cluster", options=clusters, default=[])
    else:
        sel_clusters = []
        st.selectbox("Filter by Cluster", options=["Run K-Means first"], disabled=True)
with fc3:
    view_mode = st.radio(
        "Map Color Layer",
        options=["cluster", "fitness"] if "Cluster_Label" in base_df.columns else ["fitness"],
        format_func=lambda x: "Cluster Distribution" if x == "cluster" else "Fitness Performance",
        horizontal=True,
    )

filtered = base_df.copy()
if sel_states:
    filtered = filtered[filtered["State"].isin(sel_states)]
if sel_clusters and "Cluster_Label" in filtered.columns:
    filtered = filtered[filtered["Cluster_Label"].isin(sel_clusters)]

if filtered.empty:
    st.warning("No districts match the selected filters.")
    st.stop()


@st.cache_resource(show_spinner=False)
def _cached_geojson_load():
    return load_geojson_data(allow_network_fetch=True)


geojson, geo_level, geo_msg = _cached_geojson_load()

with st.expander("Geographical Boundary Source (Real GeoJSON Only)", expanded=(geojson is None)):
    st.write(
        f"**Status:** {geo_msg}  \n"
        "SPORTSCOPE AI never generates fake coordinates or synthetic district boundaries. "
        "It uses real India District/State GeoJSON polygons when available, or falls back to State-level & hierarchical District views."
    )
    gcol1, gcol2 = st.columns(2)
    with gcol1:
        if st.button("Retry Public India GeoJSON Download", use_container_width=True):
            _cached_geojson_load.clear()
            st.rerun()
    with gcol2:
        geo_up = st.file_uploader("Upload Custom India District/State GeoJSON", type=["geojson", "json"])
        if geo_up is not None:
            try:
                parsed = json.loads(geo_up.read().decode("utf-8"))
                dist_match = detect_geojson_name_property(parsed, base_df["District"].dropna().unique().tolist())
                if dist_match:
                    INDIA_DISTRICTS_GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
                    INDIA_DISTRICTS_GEOJSON_PATH.write_text(json.dumps(parsed), encoding="utf-8")
                    _cached_geojson_load.clear()
                    st.success("Uploaded and saved District-level GeoJSON.")
                    st.rerun()
                else:
                    INDIA_STATES_GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
                    INDIA_STATES_GEOJSON_PATH.write_text(json.dumps(parsed), encoding="utf-8")
                    _cached_geojson_load.clear()
                    st.success("Uploaded and saved State-level GeoJSON.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Invalid GeoJSON file: {exc}")

map_col, detail_col = st.columns([1.45, 1.0])
clicked_district, clicked_state = None, None

with map_col:
    rendered_geo = False
    if geojson is not None and geo_level == "district":
        fig_d = plot_india_district_choropleth(filtered, geojson, view_mode=view_mode, height=560)
        if fig_d is not None:
            ev = st.plotly_chart(fig_d, use_container_width=True, on_select="rerun", key="india_dist_map")
            sel_obj = getattr(ev, "selection", None) if ev is not None else None
            pts = sel_obj.get("points", []) if isinstance(sel_obj, dict) else getattr(sel_obj, "points", []) if sel_obj is not None else []
            cd_vals = pts[0].get("customdata") if pts and isinstance(pts[0], dict) else None
            if cd_vals and len(cd_vals) >= 2:
                clicked_district, clicked_state = cd_vals[0], cd_vals[1]
            rendered_geo = True

    if not rendered_geo and geojson is not None and geo_level == "state":
        fig_s = plot_india_state_choropleth(filtered, geojson, view_mode=view_mode, height=550)
        if fig_s is not None:
            ev = st.plotly_chart(fig_s, use_container_width=True, on_select="rerun", key="india_state_map")
            sel_obj = getattr(ev, "selection", None) if ev is not None else None
            pts = sel_obj.get("points", []) if isinstance(sel_obj, dict) else getattr(sel_obj, "points", []) if sel_obj is not None else []
            cd_vals = pts[0].get("customdata") if pts and isinstance(pts[0], dict) else None
            if cd_vals and len(cd_vals) >= 1:
                clicked_state = cd_vals[0]
            st.caption("Showing real State-level GeoJSON boundaries. Click a state or select a district on the right.")
            rendered_geo = True

    if not rendered_geo:
        st.info(
            "GeoJSON boundary file could not be loaded offline. Displaying real-data hierarchical Sunburst & District Explorer "
            "(no fabricated coordinates)."
        )
        st.plotly_chart(plot_state_district_sunburst(filtered, height=540), use_container_width=True)

with detail_col:
    st.markdown("### Searchable District Explorer")
    search_q = st.text_input("Search District or State", value=clicked_state or "", placeholder="e.g., Bhiwani, Sundargarh, Odisha...")
    explorer_df = filtered.copy()
    if search_q.strip():
        q = search_q.strip().lower()
        explorer_df = explorer_df[
            explorer_df["District"].astype(str).str.lower().str.contains(q)
            | explorer_df["State"].astype(str).str.lower().str.contains(q)
        ]

    if explorer_df.empty:
        st.warning("No matching districts found.")
    else:
        options = [f"{r['District']} — {r['State']}" for _, r in explorer_df.iterrows()]
        default_idx = 0
        if clicked_district and clicked_state:
            target_lbl = f"{clicked_district} — {clicked_state}"
            if target_lbl in options:
                default_idx = options.index(target_lbl)

        selected_item = st.selectbox("Select District to Inspect", options=options, index=default_idx)
        sel_dist, sel_st = selected_item.split(" — ", 1)
        row = explorer_df[(explorer_df["District"] == sel_dist) & (explorer_df["State"] == sel_st)].iloc[0]

        lbl = str(row.get("Cluster_Label", "Not Clustered"))
        badge_bg = CLUSTER_LABEL_COLORS.get(lbl, "#1E3A5F")
        st.markdown(
            f"""
            <div class="dark-card" style="border-left: 5px solid {badge_bg}; margin-bottom:0.85rem;">
                <div style="font-size:0.78rem; color:#94A3B8; font-weight:700; text-transform:uppercase;">{row['State']}</div>
                <div style="font-size:1.38rem; font-weight:800; color:#FFFFFF; margin:4px 0 8px 0;">{row['District']}</div>
                <span class="cluster-badge" style="background:{badge_bg};">{lbl}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        dc1, dc2 = st.columns(2)
        dc1.metric(
            "Composite Fitness",
            f"{float(row['Composite_Fitness_Score']):.2f}" if "Composite_Fitness_Score" in row and pd.notna(row["Composite_Fitness_Score"]) else "N/A",
        )
        dc2.metric(
            "Historical Selections",
            f"{int(row['Historical_Selections']):,}" if "Historical_Selections" in row and pd.notna(row["Historical_Selections"]) else "N/A",
        )
        dc3, dc4 = st.columns(2)
        dc3.metric(
            "Total Participants",
            f"{int(row['Total_Participants']):,}" if "Total_Participants" in row and pd.notna(row["Total_Participants"]) else "N/A",
        )
        dc4.metric(
            "Selection Rate (%)",
            f"{float(row['Selection_Rate']):.2f}%" if "Selection_Rate" in row and pd.notna(row["Selection_Rate"]) else "N/A",
        )

        if st.button("Open Full District Insights →", type="primary", use_container_width=True):
            st.session_state["selected_insight_state"] = sel_st
            st.session_state["selected_insight_district"] = sel_dist
            st.switch_page("pages/7_District_Insights.py")

st.divider()
st.plotly_chart(plot_state_performance_bar(filtered, metric="Composite_Fitness_Score", height=380), use_container_width=True)
show_cols = [c for c in ["District", "State", "Cluster_Label", "Composite_Fitness_Score", "Historical_Selections", "Selection_Rate"] if c in explorer_df.columns]
st.dataframe(explorer_df[show_cols], use_container_width=True, hide_index=True)
