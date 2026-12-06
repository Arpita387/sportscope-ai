"""Page 7: District Insights — Deep-Dive Benchmarking & Data-Driven Observations."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.district_analysis import build_district_profile
from utils.constants import CLUSTER_LABEL_COLORS
from utils.helpers import render_demo_notice_if_needed

st.title("Intelligent District Insights")
st.caption("Select any Indian district to benchmark fitness performance against state & national averages and inspect data-driven observations.")

render_demo_notice_if_needed()

clust = st.session_state.get("clustering_result")
active_df = clust["clustered_df"] if clust is not None else st.session_state["df_active"]

if clust is None:
    st.info("Run K-Means on **AI Talent Clustering** to also view this district's assigned cluster and cluster characteristics.")

# Selectors (respect optional pre-selection from India Map)
states = sorted(active_df["State"].dropna().astype(str).unique().tolist())
default_state = st.session_state.get("selected_insight_state")
state_idx = states.index(default_state) if default_state in states else 0

sc1, sc2 = st.columns(2)
with sc1:
    sel_state = st.selectbox("Select State / UT", options=states, index=state_idx)

state_districts = sorted(active_df[active_df["State"] == sel_state]["District"].dropna().astype(str).unique().tolist())
default_dist = st.session_state.get("selected_insight_district")
dist_idx = state_districts.index(default_dist) if default_dist in state_districts else 0

with sc2:
    sel_district = st.selectbox("Select District", options=state_districts, index=dist_idx)

profile = build_district_profile(active_df, sel_state, sel_district)
row = profile["row"]
comp_df = profile["comparison_df"]

# District Header Banner Card
lbl = profile["cluster_label"] or "Not Yet Clustered"
badge_bg = CLUSTER_LABEL_COLORS.get(lbl, "#1E3A5F")
st.markdown(
    f"""
    <div class="dark-card" style="border-left: 6px solid {badge_bg}; margin-bottom: 1rem;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
            <div>
                <div style="font-size:0.82rem; font-weight:700; color:#94A3B8; text-transform:uppercase;">{sel_state}</div>
                <h2 style="margin:2px 0 4px 0; color:#FFFFFF;">{sel_district}</h2>
                <div style="font-size:0.88rem; color:#CBD5E1;">{profile['cluster_desc'] or 'Run AI Talent Clustering to assign a potential tier.'}</div>
            </div>
            <div>
                <span class="cluster-badge" style="background:{badge_bg}; font-size:0.9rem; padding:0.4rem 0.95rem;">{lbl}</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# District KPIs
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Composite Fitness",
    f"{float(row['Composite_Fitness_Score']):.2f}" if "Composite_Fitness_Score" in row and pd.notna(row["Composite_Fitness_Score"]) else "N/A",
)
k2.metric(
    "National Rank",
    f"#{profile['nat_rank']} / {profile['nat_total']}" if profile["nat_rank"] else "N/A",
)
k3.metric(
    "State Rank",
    f"#{profile['state_rank']} / {profile['state_total']}" if profile["state_rank"] else "N/A",
)
k4.metric(
    "Total Participants",
    f"{int(row['Total_Participants']):,}" if "Total_Participants" in row and pd.notna(row["Total_Participants"]) else "N/A",
)
k5.metric(
    "Historical Selections",
    f"{int(row['Historical_Selections']):,}" if "Historical_Selections" in row and pd.notna(row["Historical_Selections"]) else "N/A",
    delta=f"Rate: {float(row['Selection_Rate']):.2f}%" if "Selection_Rate" in row and pd.notna(row["Selection_Rate"]) else None,
)

st.divider()

# Benchmark Chart & Demographics
ch_l, ch_r = st.columns([1.45, 1.0])

with ch_l:
    if not comp_df.empty:
        fig = go.Figure()
        fig.add_trace(go.Bar(name=sel_district, x=comp_df["Parameter"], y=comp_df["District_Score"], marker_color="#10B981"))
        fig.add_trace(go.Bar(name=f"{sel_state} Avg", x=comp_df["Parameter"], y=comp_df["State_Average"], marker_color="#3B82F6"))
        fig.add_trace(go.Bar(name="National Avg", x=comp_df["Parameter"], y=comp_df["National_Average"], marker_color="#64748B"))
        fig.update_layout(
            template="plotly_dark",
            barmode="group",
            title=f"{sel_district} vs. State & National Fitness Averages",
            height=420,
            paper_bgcolor="#0F1A2E",
            plot_bgcolor="#0B1324",
            font=dict(color="#CBD5E1"),
            yaxis_title="Score",
        )
        st.plotly_chart(fig, use_container_width=True)

with ch_r:
    st.markdown("#### Demographic & Anthropometric Summary")
    demo_items = [
        ("Average Age", f"{row.get('Average_Age', 'N/A')} yrs"),
        ("Average Height", f"{row.get('Average_Height', 'N/A')} cm"),
        ("Average Weight", f"{row.get('Average_Weight', 'N/A')} kg"),
        ("Average BMI", f"{row.get('BMI_Average', 'N/A')}"),
    ]
    st.dataframe(pd.DataFrame(demo_items, columns=["Metric", "Value"]), use_container_width=True, hide_index=True)

    if {"Male_Participants", "Female_Participants"}.issubset(row.keys()) and pd.notna(row["Male_Participants"]):
        g_df = pd.DataFrame(
            {
                "Gender": ["Male", "Female"],
                "Participants": [int(row["Male_Participants"]), int(row["Female_Participants"])],
            }
        )
        gfig = px.pie(
            g_df,
            names="Gender",
            values="Participants",
            hole=0.55,
            color="Gender",
            color_discrete_map={"Male": "#3B82F6", "Female": "#10B981"},
            title="Gender Participation Share",
        )
        gfig.update_layout(
            template="plotly_dark",
            height=250,
            margin=dict(l=10, r=10, t=40, b=10),
            paper_bgcolor="#0F1A2E",
            font=dict(color="#CBD5E1"),
        )
        st.plotly_chart(gfig, use_container_width=True)

# Parameter Comparison Table
st.markdown("#### Parameter-by-Parameter Benchmark Table")
if not comp_df.empty:
    st.dataframe(
        comp_df.drop(columns=["Column"]),
        use_container_width=True,
        hide_index=True,
    )

# Data-Driven Observations
st.markdown("#### Automated Data-Driven Observations")
for obs in profile["observations"]:
    st.markdown(f'<div class="insight-item positive">{obs}</div>', unsafe_allow_html=True)
