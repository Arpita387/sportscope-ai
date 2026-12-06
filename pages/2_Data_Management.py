"""Page 2: Data Management — Upload, Validate, Preprocess, Filter & Export."""

import pandas as pd
import streamlit as st

from modules.data_processing import (
    get_sample_csv_template,
    inspect_dataset,
    load_demo_dataset,
    preprocess_dataset,
)
from modules.database import list_saved_datasets, load_saved_dataset, save_dataset_record
from utils.helpers import render_demo_notice_if_needed, reset_analysis_state

st.title("Data Management & Quality Audit")
st.caption("Upload district-level CSV datasets, inspect schema & missingness, apply explicit preprocessing, and export clean data.")

render_demo_notice_if_needed()

# Upload & Template Section
up_col1, up_col2, up_col3 = st.columns([2.2, 1.1, 1.2])
with up_col1:
    uploaded = st.file_uploader(
        "Upload District-Level Fitness CSV",
        type=["csv"],
        help="Upload a CSV containing State, District, fitness test scores, demographics, and optional historical selection records.",
    )
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            if st.button("Activate Uploaded Dataset", type="primary"):
                inspection_chk = inspect_dataset(raw_df)
                if inspection_chk["missing_required"]:
                    st.error(
                        f"Cannot activate dataset: missing required column(s): {', '.join(inspection_chk['missing_required'])}."
                    )
                else:
                    from modules.data_processing import compute_composite_fitness
                    clean_df = compute_composite_fitness(raw_df)
                    st.session_state["df_active"] = clean_df
                    st.session_state["dataset_name"] = uploaded.name
                    st.session_state["is_demo_data"] = False
                    st.session_state["preprocessing_log"] = [
                        f"Uploaded and activated '{uploaded.name}' ({len(clean_df)} rows, {len(clean_df.columns)} cols)."
                    ]
                    save_dataset_record(uploaded.name, clean_df, is_demo=False)
                    reset_analysis_state()
                    st.success(f"Activated '{uploaded.name}' and saved snapshot to SQLite history.")
                    st.rerun()
        except Exception as exc:
            st.error(f"Failed to read uploaded CSV: {exc}")

with up_col2:
    st.markdown("##### Sample Template")
    st.download_button(
        label="Download CSV Template",
        data=get_sample_csv_template(),
        file_name="sportscope_template.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if st.button("Restore Demo Dataset", use_container_width=True):
        st.session_state["df_active"] = load_demo_dataset()
        st.session_state["dataset_name"] = "demo_fitness_data.csv"
        st.session_state["is_demo_data"] = True
        st.session_state["preprocessing_log"] = [
            "Restored synthetic demonstration dataset (DEMO DATA)."
        ]
        reset_analysis_state()
        st.rerun()

with up_col3:
    st.markdown("##### SQLite Saved Snapshots")
    saved_list = list_saved_datasets(limit=10)
    if saved_list:
        options = {f"#{r['id']} {r['name']} ({r['row_count']} rows)": r for r in saved_list}
        chosen = st.selectbox("Restore saved dataset", options=list(options.keys()), label_visibility="collapsed")
        if st.button("Load Snapshot", use_container_width=True):
            meta = options[chosen]
            loaded = load_saved_dataset(meta["id"])
            if loaded is not None:
                from modules.data_processing import compute_composite_fitness
                st.session_state["df_active"] = compute_composite_fitness(loaded)
                st.session_state["dataset_name"] = meta["name"]
                st.session_state["is_demo_data"] = bool(meta["is_demo"])
                st.session_state["preprocessing_log"] = [f"Loaded snapshot #{meta['id']} ({meta['name']}) from SQLite."]
                reset_analysis_state()
                st.rerun()
    else:
        st.caption("No uploaded snapshots stored in SQLite yet.")

st.divider()

df = st.session_state["df_active"]
report = inspect_dataset(df)

# Dimensions & Schema Overview
d1, d2, d3, d4, d5 = st.columns(5)
d1.metric("Rows (Districts)", report["row_count"])
d2.metric("Columns", report["col_count"])
d3.metric("Missing Cells", sum(report["missing_values_by_col"].values()))
d4.metric("Exact Duplicates", report["exact_duplicates"])
d5.metric("District Duplicates", report["district_duplicates"])

if report["warnings"]:
    for w in report["warnings"]:
        st.warning(w)
else:
    st.success("Schema & Data Quality Check Passed: No missing values, invalid numerics, or duplicate records detected.")

# Column Inspection Tabs
tab_preview, tab_quality, tab_preprocess, tab_stats = st.tabs(
    ["Dataset Preview & Filter", "Column & Missingness Audit", "Explicit Preprocessing", "Statistical Summary"]
)

with tab_preview:
    f1, f2 = st.columns(2)
    states = ["All"] + sorted(df["State"].dropna().astype(str).unique().tolist()) if "State" in df.columns else ["All"]
    sel_state = f1.selectbox("Filter by State", states)
    filtered_df = df if sel_state == "All" else df[df["State"] == sel_state]
    districts = ["All"] + sorted(filtered_df["District"].dropna().astype(str).unique().tolist()) if "District" in filtered_df.columns else ["All"]
    sel_dist = f2.selectbox("Filter by District", districts)
    if sel_dist != "All":
        filtered_df = filtered_df[filtered_df["District"] == sel_dist]

    st.dataframe(filtered_df, use_container_width=True, height=400)
    st.download_button(
        label="Download Filtered / Processed CSV",
        data=filtered_df.to_csv(index=False),
        file_name=f"processed_{st.session_state['dataset_name']}",
        mime="text/csv",
    )

with tab_quality:
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### Column Coverage")
        cov_rows = []
        for col in report["columns"]:
            dtype = str(df[col].dtype)
            miss = report["missing_values_by_col"].get(col, 0)
            inv = report["invalid_numeric"].get(col, 0)
            cov_rows.append({"Column": col, "Dtype": dtype, "Missing": miss, "Invalid/Negative": inv})
        st.dataframe(pd.DataFrame(cov_rows), use_container_width=True, hide_index=True)

    with c_right:
        st.markdown("#### Feature Group Status")
        st.write("**Required Columns:**", ", ".join(report["columns"][:2]) if not report["missing_required"] else f"Missing: {report['missing_required']}")
        st.write("**Fitness Columns Found:**", ", ".join(report["available_fitness"]) or "None")
        if report["missing_fitness"]:
            st.info(f"Optional fitness columns not present: {', '.join(report['missing_fitness'])}")
        st.write("**Demographic Columns Found:**", ", ".join(report["available_demographics"]) or "None")
        st.write("**Historical Selection Columns:**", ", ".join(report["available_historical"]) or "None")

with tab_preprocess:
    st.markdown(
        "Configure explicit preprocessing actions below. **SPORTSCOPE AI never silently replaces missing or invalid values** "
        "without logging your chosen action."
    )
    p1, p2 = st.columns(2)
    dup_choice = p1.selectbox(
        "Duplicate Handling",
        options=["keep_all", "drop_exact", "drop_district_dups"],
        format_func=lambda x: {
            "keep_all": "Keep all rows as-is",
            "drop_exact": "Remove exact duplicate rows",
            "drop_district_dups": "Keep first row per (State, District)",
        }[x],
    )
    miss_choice = p2.selectbox(
        "Missing Value Handling",
        options=["keep_unmodified", "drop_incomplete", "impute_median", "impute_mean"],
        format_func=lambda x: {
            "keep_unmodified": "Leave missing values unmodified (flag in ML)",
            "drop_incomplete": "Drop rows with missing values",
            "impute_median": "Explicitly impute numeric NaNs with column Median",
            "impute_mean": "Explicitly impute numeric NaNs with column Mean",
        }[x],
    )
    coerce_chk = st.checkbox("Convert non-numeric / negative cells in numeric columns to NaN before handling", value=True)
    derive_sel = st.checkbox("Compute Selection_Rate (%) if Historical_Selections & Total_Participants exist", value=True)

    if st.button("Apply Preprocessing & Save Snapshot", type="primary"):
        processed, log = preprocess_dataset(
            df,
            duplicate_action=dup_choice,
            missing_action=miss_choice,
            coerce_invalid_to_nan=coerce_chk,
            compute_selection_rate_if_missing=derive_sel,
        )
        st.session_state["df_active"] = processed
        st.session_state["preprocessing_log"] = log
        save_dataset_record(
            f"cleaned_{st.session_state['dataset_name']}",
            processed,
            is_demo=st.session_state.get("is_demo_data", True),
        )
        reset_analysis_state()
        st.success("Preprocessing applied and audit log updated.")
        st.rerun()

    st.markdown("#### Preprocessing Audit Log")
    for entry in st.session_state.get("preprocessing_log", []):
        st.markdown(f"- {entry}")

with tab_stats:
    st.markdown("#### Descriptive Statistics (Numeric Features)")
    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        st.dataframe(num_df.describe().T.round(2), use_container_width=True)
    else:
        st.info("No numeric columns available for summary statistics.")
