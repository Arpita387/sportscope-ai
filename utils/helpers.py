"""Shared Streamlit session state, CSS loader, and sidebar branding helpers."""

import streamlit as st

from modules.clustering import evaluate_k_range, run_kmeans_pipeline
from modules.data_processing import get_numeric_ml_candidates, load_demo_dataset
from modules.database import init_db
from modules.validation import check_historical_columns, compute_historical_validation
from utils.constants import APP_NAME, APP_TAGLINE, CSS_PATH, FITNESS_SCORE_COLUMNS, LOGO_PATH, PROJECT_ID


def load_custom_css() -> None:
    """Inject custom dark-mode CSS styling from assets/style.css."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def run_default_ml_for_active_df() -> None:
    """Automatically run default K-Means + validation on the active dataset so dashboards are immediately live."""
    df = st.session_state.get("df_active")
    if df is None or len(df) < 4:
        return
    feats = [c for c in FITNESS_SCORE_COLUMNS if c in df.columns] or get_numeric_ml_candidates(df)[:6]
    if not feats:
        return
    try:
        eval_res = evaluate_k_range(df, feats, k_min=2, k_max=min(8, len(df) - 1))
        st.session_state["eval_result"] = eval_res
        # Default to 4 clusters if feasible, else recommended_k
        default_k = 4 if len(df) >= 6 else eval_res["recommended_k"]
        clust_res = run_kmeans_pipeline(df, feats, n_clusters=default_k, random_state=42)
        st.session_state["clustering_result"] = clust_res
        if check_historical_columns(clust_res["clustered_df"])["is_available"]:
            st.session_state["validation_result"] = compute_historical_validation(clust_res["clustered_df"])
    except Exception:
        pass


def init_session_state() -> None:
    """Initialize global session state keys cleanly and precompute default ML insights."""
    init_db()
    if "df_active" not in st.session_state:
        st.session_state["df_active"] = load_demo_dataset()
        st.session_state["dataset_name"] = "demo_fitness_data.csv"
        st.session_state["is_demo_data"] = True
        st.session_state["preprocessing_log"] = [
            "Loaded default synthetic demonstration dataset (DEMO DATA)."
        ]
    if "clustering_result" not in st.session_state:
        st.session_state["clustering_result"] = None
    if "eval_result" not in st.session_state:
        st.session_state["eval_result"] = None
    if "validation_result" not in st.session_state:
        st.session_state["validation_result"] = None

    if st.session_state["clustering_result"] is None:
        run_default_ml_for_active_df()


def reset_analysis_state() -> None:
    """Reset clustering, evaluation, and validation results while keeping active dataset."""
    st.session_state["clustering_result"] = None
    st.session_state["eval_result"] = None
    st.session_state["validation_result"] = None


def render_sidebar_branding() -> None:
    """Render consistent dark-mode branding, dataset status badge, and reset controls in sidebar."""
    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.markdown(f"## {APP_NAME}")
        st.caption(f"{APP_TAGLINE} • `{PROJECT_ID}`")
        st.divider()

        ds_name = st.session_state.get("dataset_name", "Unknown")
        is_demo = st.session_state.get("is_demo_data", True)
        df = st.session_state.get("df_active")
        n_rows = len(df) if df is not None else 0
        n_states = int(df["State"].nunique()) if df is not None and "State" in df.columns else 0

        badge_color = "#F59E0B" if is_demo else "#10B981"
        badge_text = "DEMO DATA (SYNTHETIC)" if is_demo else "ACTIVE DATASET"
        st.markdown(
            f"""
            <div style="background: rgba(15,26,46,0.9); border: 1px solid #1E2E4A;
                        border-left: 4px solid {badge_color}; border-radius: 10px; padding: 0.7rem 0.85rem; margin-bottom: 0.75rem;">
                <div style="font-size: 0.68rem; font-weight: 700; letter-spacing: 0.06em; color: {badge_color};">{badge_text}</div>
                <div style="font-size: 0.86rem; font-weight: 700; color: #FFFFFF; margin-top: 2px;">{ds_name}</div>
                <div style="font-size: 0.76rem; color: #94A3B8; margin-top: 4px;">{n_rows} districts • {n_states} states</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        clust = st.session_state.get("clustering_result")
        if clust is not None:
            st.markdown(
                f"""
                <div style="background: rgba(16,185,129,0.12); border: 1px solid rgba(16,185,129,0.38);
                            border-radius: 10px; padding: 0.6rem 0.85rem; margin-bottom: 0.75rem;">
                    <div style="font-size: 0.7rem; font-weight: 700; color: #34D399;">K-MEANS ACTIVE</div>
                    <div style="font-size: 0.82rem; color: #FFFFFF; margin-top: 2px;">
                        k = {clust['n_clusters']} clusters • Sil: {clust['silhouette_score']:.3f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        col1, col2 = st.columns(2)
        with col1:
            if st.button("Reset ML", use_container_width=True, help="Clear clustering and validation state"):
                reset_analysis_state()
                st.rerun()
        with col2:
            if st.button("Load Demo", use_container_width=True, help="Reload synthetic demo dataset"):
                st.session_state["df_active"] = load_demo_dataset()
                st.session_state["dataset_name"] = "demo_fitness_data.csv"
                st.session_state["is_demo_data"] = True
                st.session_state["preprocessing_log"] = [
                    "Reloaded default synthetic demonstration dataset (DEMO DATA)."
                ]
                reset_analysis_state()
                run_default_ml_for_active_df()
                st.rerun()


def render_demo_notice_if_needed() -> None:
    """Show a sleek dark-mode synthetic-data disclaimer whenever demo data is active."""
    if st.session_state.get("is_demo_data", True):
        st.markdown(
            """
            <div class="demo-banner">
                <strong>DEMO DATA NOTICE:</strong> Exploring synthetic demonstration records for
                <strong>SPORTSCOPE AI (SIH26067)</strong> — not official government or actual selection records.
                Upload real CSV data in <strong>Data Management</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
