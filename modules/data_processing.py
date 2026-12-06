"""Data loading, validation, inspection, and explicit preprocessing utilities."""

from io import StringIO
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.constants import (
    ALL_EXPECTED_COLUMNS,
    DEMOGRAPHIC_COLUMNS,
    DEMO_DATA_PATH,
    FITNESS_SCORE_COLUMNS,
    HISTORICAL_COLUMNS,
    REQUIRED_COLUMNS,
)


def load_demo_dataset() -> pd.DataFrame:
    """Load the bundled synthetic demonstration dataset."""
    if not DEMO_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Demo dataset not found at {DEMO_DATA_PATH}. Please upload a CSV dataset."
        )
    df = pd.read_csv(DEMO_DATA_PATH)
    return compute_composite_fitness(df)


def compute_composite_fitness(df: pd.DataFrame) -> pd.DataFrame:
    """Compute row-wise Composite_Fitness_Score from available fitness score columns.

    Rows missing all fitness scores retain NaN instead of being silently filled with 0.
    """
    out = df.copy()
    avail_fitness = [c for c in FITNESS_SCORE_COLUMNS if c in out.columns]
    if avail_fitness:
        numeric_block = out[avail_fitness].apply(pd.to_numeric, errors="coerce")
        out["Composite_Fitness_Score"] = numeric_block.mean(axis=1, skipna=True).round(2)
    return out


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform comprehensive schema, missingness, type, and duplicate inspection."""
    warnings: List[str] = []

    cols = list(df.columns)
    missing_required = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing_required:
        warnings.append(
            f"Missing required identifier column(s): {', '.join(missing_required)}."
        )

    available_fitness = [c for c in FITNESS_SCORE_COLUMNS if c in cols]
    missing_fitness = [c for c in FITNESS_SCORE_COLUMNS if c not in cols]
    if not available_fitness:
        warnings.append(
            "No standard fitness-test score columns found (e.g., Speed_Test_Score, Endurance_Test_Score)."
        )
    elif missing_fitness:
        warnings.append(
            f"Optional fitness columns absent: {', '.join(missing_fitness)}. Analysis will use available metrics."
        )

    available_demographics = [c for c in DEMOGRAPHIC_COLUMNS if c in cols]
    available_historical = [c for c in HISTORICAL_COLUMNS if c in cols]
    if not available_historical:
        warnings.append(
            "Historical selection columns (Historical_Selections, Selection_Rate) are not present. "
            "Historical Validation will require uploading or merging selection records."
        )

    # Check missing values per column
    missing_counts = {
        col: int(df[col].isna().sum())
        for col in cols
        if int(df[col].isna().sum()) > 0
    }
    if missing_counts:
        total_missing = sum(missing_counts.values())
        warnings.append(
            f"Detected {total_missing} missing cell(s) across {len(missing_counts)} column(s). "
            "No values have been silently replaced."
        )

    # Check invalid numeric entries (non-numeric strings or negative values in expected numeric columns)
    invalid_numeric: Dict[str, int] = {}
    expected_numeric = [
        c for c in (DEMOGRAPHIC_COLUMNS + FITNESS_SCORE_COLUMNS + HISTORICAL_COLUMNS) if c in cols
    ]
    for col in expected_numeric:
        series = df[col]
        non_null = series.dropna()
        coerced = pd.to_numeric(non_null, errors="coerce")
        bad_type_count = int(coerced.isna().sum())
        neg_count = int((coerced.dropna() < 0).sum())
        total_bad = bad_type_count + neg_count
        if total_bad > 0:
            invalid_numeric[col] = total_bad

    if invalid_numeric:
        warnings.append(
            "Detected non-numeric or negative values in numeric column(s): "
            + ", ".join(f"{k} ({v})" for k, v in invalid_numeric.items())
            + "."
        )

    exact_duplicates = int(df.duplicated().sum())
    district_duplicates = 0
    if "State" in cols and "District" in cols:
        district_duplicates = int(df.duplicated(subset=["State", "District"]).sum())

    if exact_duplicates > 0:
        warnings.append(f"Found {exact_duplicates} exact duplicate row(s).")
    if district_duplicates > 0:
        warnings.append(
            f"Found {district_duplicates} duplicate (State, District) combination(s)."
        )

    return {
        "row_count": int(len(df)),
        "col_count": int(len(cols)),
        "columns": cols,
        "missing_required": missing_required,
        "available_fitness": available_fitness,
        "missing_fitness": missing_fitness,
        "available_demographics": available_demographics,
        "available_historical": available_historical,
        "missing_values_by_col": missing_counts,
        "invalid_numeric": invalid_numeric,
        "exact_duplicates": exact_duplicates,
        "district_duplicates": district_duplicates,
        "warnings": warnings,
        "is_valid_minimum": len(missing_required) == 0 and len(df) >= 3,
    }


def preprocess_dataset(
    df: pd.DataFrame,
    duplicate_action: str = "keep_all",
    missing_action: str = "keep_unmodified",
    coerce_invalid_to_nan: bool = False,
    compute_selection_rate_if_missing: bool = False,
) -> Tuple[pd.DataFrame, List[str]]:
    """Apply explicit, user-selected preprocessing actions and return audit summary."""
    out = df.copy()
    log: List[str] = []

    # Strip whitespace in State / District identifiers
    for col in ("State", "District"):
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    expected_numeric = [
        c for c in (DEMOGRAPHIC_COLUMNS + FITNESS_SCORE_COLUMNS + HISTORICAL_COLUMNS)
        if c in out.columns
    ]

    if coerce_invalid_to_nan:
        coerced_total = 0
        for col in expected_numeric:
            before_na = int(out[col].isna().sum())
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out.loc[out[col] < 0, col] = np.nan
            after_na = int(out[col].isna().sum())
            diff = after_na - before_na
            if diff > 0:
                coerced_total += diff
                log.append(f"Converted {diff} invalid/negative value(s) in '{col}' to NaN.")
        if coerced_total == 0:
            log.append("Checked numeric columns: no invalid/negative cells required conversion.")

    # Duplicate handling
    initial_rows = len(out)
    if duplicate_action == "drop_exact":
        out = out.drop_duplicates().reset_index(drop=True)
        removed = initial_rows - len(out)
        log.append(f"Duplicate handling: removed {removed} exact duplicate row(s).")
    elif duplicate_action == "drop_district_dups" and {"State", "District"}.issubset(out.columns):
        out = out.drop_duplicates(subset=["State", "District"], keep="first").reset_index(drop=True)
        removed = initial_rows - len(out)
        log.append(f"Duplicate handling: removed {removed} duplicate (State, District) row(s).")
    else:
        log.append("Duplicate handling: kept all rows as uploaded.")

    # Missing value handling (only when explicitly chosen)
    if missing_action == "drop_incomplete":
        before = len(out)
        check_cols = [c for c in (REQUIRED_COLUMNS + expected_numeric) if c in out.columns]
        out = out.dropna(subset=check_cols).reset_index(drop=True)
        log.append(f"Missing values: removed {before - len(out)} row(s) containing missing values.")
    elif missing_action in ("impute_median", "impute_mean"):
        strategy = "median" if missing_action == "impute_median" else "mean"
        imputed_cols = []
        for col in expected_numeric:
            numeric_col = pd.to_numeric(out[col], errors="coerce")
            na_count = int(numeric_col.isna().sum())
            if na_count > 0 and numeric_col.notna().any():
                fill_val = float(numeric_col.median() if strategy == "median" else numeric_col.mean())
                out[col] = numeric_col.fillna(round(fill_val, 2))
                imputed_cols.append(f"{col} ({na_count} -> {fill_val:.2f})")
        if imputed_cols:
            log.append(f"Missing values ({strategy} imputation): " + ", ".join(imputed_cols) + ".")
        else:
            log.append(f"Missing values ({strategy} imputation): no missing numeric values found.")
    else:
        log.append("Missing values: left unmodified (incomplete rows will be flagged during ML).")

    if (
        compute_selection_rate_if_missing
        and "Historical_Selections" in out.columns
        and "Total_Participants" in out.columns
        and "Selection_Rate" not in out.columns
    ):
        valid_mask = out["Total_Participants"] > 0
        out.loc[valid_mask, "Selection_Rate"] = (
            (out.loc[valid_mask, "Historical_Selections"] / out.loc[valid_mask, "Total_Participants"]) * 100.0
        ).round(2)
        log.append("Derived 'Selection_Rate' (%) from Historical_Selections / Total_Participants.")

    out = compute_composite_fitness(out)
    log.append("Updated 'Composite_Fitness_Score' from available fitness parameters.")
    return out, log


def get_sample_csv_template() -> str:
    """Return a clean downloadable CSV template with all expected headers and two guide rows."""
    sample_rows = [
        {
            "State": "Example_State_A",
            "District": "Example_District_1",
            "Total_Participants": 2500,
            "Male_Participants": 1400,
            "Female_Participants": 1100,
            "Average_Age": 15.1,
            "Average_Height": 162.4,
            "Average_Weight": 53.8,
            "BMI_Average": 20.4,
            "Speed_Test_Score": 76.5,
            "Endurance_Test_Score": 78.2,
            "Strength_Test_Score": 72.0,
            "Flexibility_Test_Score": 74.1,
            "Agility_Test_Score": 77.3,
            "Balance_Test_Score": 75.0,
            "Historical_Selections": 28,
            "Selection_Rate": 1.12,
        },
        {
            "State": "Example_State_B",
            "District": "Example_District_2",
            "Total_Participants": 1800,
            "Male_Participants": 1050,
            "Female_Participants": 750,
            "Average_Age": 14.6,
            "Average_Height": 159.0,
            "Average_Weight": 50.5,
            "BMI_Average": 19.98,
            "Speed_Test_Score": 68.0,
            "Endurance_Test_Score": 71.5,
            "Strength_Test_Score": 65.4,
            "Flexibility_Test_Score": 69.2,
            "Agility_Test_Score": 70.1,
            "Balance_Test_Score": 67.8,
            "Historical_Selections": 9,
            "Selection_Rate": 0.50,
        },
    ]
    buf = StringIO()
    pd.DataFrame(sample_rows, columns=ALL_EXPECTED_COLUMNS).to_csv(buf, index=False)
    return buf.getvalue()


def get_numeric_ml_candidates(df: pd.DataFrame) -> List[str]:
    """Return numeric columns suitable for K-Means clustering (excluding identifiers & selection outcomes)."""
    exclude = {"State", "District", "Historical_Selections", "Selection_Rate", "Composite_Fitness_Score"}
    candidates = []
    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            candidates.append(col)
    return candidates
