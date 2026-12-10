"""Profiling engine: missing matrix, cardinality, distributions, outliers, correlations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import ProfilingConfig
from src.common.schemas import ColumnProfile
from src.module1_profiling.metadata_engine import (
    DATE_RE,
    EMAIL_RE,
    POSTCODE_RE,
    detect_mixed_types,
    detect_pii,
    infer_column_dtype,
    infer_semantic_type,
)


def _safe_float(val: Any) -> Optional[float]:
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    return round(float(val), 6)


def compute_missing_matrix_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize row-level and column-level missingness patterns."""
    if df.empty:
        return {
            "total_cells": 0,
            "missing_cells": 0,
            "rows_with_any_missing": 0,
            "rows_with_multiple_missing": 0,
            "max_missing_in_row": 0,
            "per_column_missing_pct": {},
            "co_missing_pairs": [],
        }

    null_mask = df.isna()
    row_missing_counts = null_mask.sum(axis=1)
    per_col_pct = {col: round(float(null_mask[col].mean() * 100.0), 3) for col in df.columns}

    # Find pairs of columns that tend to be missing together
    co_missing_pairs: List[Dict[str, Any]] = []
    cols_with_nulls = [c for c in df.columns if null_mask[c].any()]
    for i, c1 in enumerate(cols_with_nulls):
        for c2 in cols_with_nulls[i + 1 :]:
            both = int((null_mask[c1] & null_mask[c2]).sum())
            if both > 0:
                co_missing_pairs.append({"col_a": c1, "col_b": c2, "co_missing_rows": both})

    co_missing_pairs.sort(key=lambda x: x["co_missing_rows"], reverse=True)

    return {
        "total_cells": int(df.shape[0] * df.shape[1]),
        "missing_cells": int(null_mask.values.sum()),
        "rows_with_any_missing": int((row_missing_counts > 0).sum()),
        "rows_with_multiple_missing": int((row_missing_counts > 1).sum()),
        "max_missing_in_row": int(row_missing_counts.max()),
        "per_column_missing_pct": per_col_pct,
        "co_missing_pairs": co_missing_pairs[:10],
    }


def compute_correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> Dict[str, Dict[str, Optional[float]]]:
    """Compute correlation matrix for numeric columns with JSON-safe values."""
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return {}

    corr = numeric_df.corr(method=method)
    result: Dict[str, Dict[str, Optional[float]]] = {}
    for col in corr.columns:
        result[str(col)] = {
            str(other): _safe_float(corr.loc[col, other]) for other in corr.columns
        }
    return result


def _detect_format_anomalies(series: pd.Series, semantic_type: str) -> List[str]:
    anomalies: List[str] = []
    non_null = series.dropna()
    if non_null.empty:
        return anomalies

    as_str = non_null.astype(str).str.strip()

    if semantic_type == "EMAIL":
        invalid = int((~as_str.apply(lambda x: bool(EMAIL_RE.match(x)))).sum())
        if invalid > 0:
            anomalies.append(f"{invalid} values do not match valid email syntax")
    elif semantic_type == "PHONE":
        # Flag negative signs or invalid digit counts
        neg_prefixed = int(as_str.str.startswith("-").sum())
        cleaned_digits = as_str.str.replace(r"\D", "", regex=True)
        bad_len = int((cleaned_digits.str.len() < 10).sum())
        if neg_prefixed > 0:
            anomalies.append(f"{neg_prefixed} phone numbers contain unexpected leading '-' sign")
        if bad_len > 0:
            anomalies.append(f"{bad_len} phone numbers have fewer than 10 digits")
    elif semantic_type == "POSTCODE":
        invalid_pc = int((~as_str.apply(lambda x: bool(POSTCODE_RE.match(x)))).sum())
        if invalid_pc > 0:
            anomalies.append(f"{invalid_pc} postcodes fail standard postcode pattern")
    elif semantic_type == "DATE":
        invalid_dt = int((~as_str.apply(lambda x: bool(DATE_RE.match(x)))).sum())
        if invalid_dt > 0:
            anomalies.append(f"{invalid_dt} date entries fail expected date formats")
    elif semantic_type in {"CATEGORICAL", "TEXT"}:
        # Check for case/whitespace inconsistency
        stripped_lower = as_str.str.lower()
        if stripped_lower.nunique() < as_str.nunique():
            diff = int(as_str.nunique() - stripped_lower.nunique())
            anomalies.append(f"{diff} case/whitespace variants detected across categories")

    return anomalies


def profile_columns(df: pd.DataFrame, config: ProfilingConfig) -> List[ColumnProfile]:
    """Profile each column for types, semantic meaning, stats, cardinality, and anomalies."""
    profiles: List[ColumnProfile] = []
    total_rows = max(len(df), 1)

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()
        non_null_count = int(len(non_null))
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total_rows) * 100.0, 3)

        inferred_type = infer_column_dtype(series)
        semantic_type = infer_semantic_type(col, series)
        mixed_type, mixed_breakdown = detect_mixed_types(series, config.sample_size_for_type_check)
        is_pii, pii_reasons = detect_pii(col, semantic_type, series, config.pii_columns_keywords)

        unique_count = int(non_null.nunique()) if non_null_count > 0 else 0
        cardinality_ratio = round(unique_count / max(non_null_count, 1), 4)
        is_constant = unique_count <= 1 and non_null_count > 0
        is_high_cardinality = cardinality_ratio >= config.high_cardinality_threshold and non_null_count >= 10

        vc = non_null.astype(str).value_counts().head(config.top_k_values)
        top_values = [{"value": str(idx), "count": int(cnt)} for idx, cnt in vc.items()]

        numeric_stats: Optional[Dict[str, Optional[float]]] = None
        outlier_count_iqr = 0
        outlier_pct_iqr = 0.0

        if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
            num_clean = pd.to_numeric(non_null, errors="coerce").dropna()
            if not num_clean.empty:
                q1 = float(num_clean.quantile(0.25))
                q3 = float(num_clean.quantile(0.75))
                iqr = q3 - q1
                lower = q1 - config.outlier_iqr_multiplier * iqr
                upper = q3 + config.outlier_iqr_multiplier * iqr
                if iqr > 0:
                    outliers = num_clean[(num_clean < lower) | (num_clean > upper)]
                    outlier_count_iqr = int(len(outliers))
                    outlier_pct_iqr = round((outlier_count_iqr / len(num_clean)) * 100.0, 3)

                numeric_stats = {
                    "mean": _safe_float(num_clean.mean()),
                    "std": _safe_float(num_clean.std()) if len(num_clean) > 1 else 0.0,
                    "min": _safe_float(num_clean.min()),
                    "q25": _safe_float(q1),
                    "median": _safe_float(num_clean.median()),
                    "q75": _safe_float(q3),
                    "max": _safe_float(num_clean.max()),
                    "skewness": _safe_float(num_clean.skew()) if len(num_clean) > 2 else 0.0,
                    "kurtosis": _safe_float(num_clean.kurt()) if len(num_clean) > 3 else 0.0,
                }

        format_anomalies = _detect_format_anomalies(series, semantic_type)

        profiles.append(
            ColumnProfile(
                name=str(col),
                pandas_dtype=str(series.dtype),
                inferred_type=inferred_type,
                semantic_type=semantic_type,
                pii=is_pii,
                pii_reasons=pii_reasons,
                mixed_type=mixed_type,
                mixed_type_breakdown=mixed_breakdown,
                non_null_count=non_null_count,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                cardinality_ratio=cardinality_ratio,
                is_constant=is_constant,
                is_high_cardinality=is_high_cardinality,
                top_values=top_values,
                numeric_stats=numeric_stats,
                outlier_count_iqr=outlier_count_iqr,
                outlier_pct_iqr=outlier_pct_iqr,
                format_anomalies=format_anomalies,
            )
        )

    return profiles
