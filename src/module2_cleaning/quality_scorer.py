"""Data quality scoring engine: completeness, uniqueness, validity, consistency."""

from __future__ import annotations

import re
from typing import List

import pandas as pd

from src.common.schemas import ExpectedColumnSchema, QualityScoreBreakdown
from src.module1_profiling.metadata_engine import DATE_RE, EMAIL_RE, POSTCODE_RE


def compute_quality_score(
    df: pd.DataFrame,
    schemas: List[ExpectedColumnSchema],
) -> QualityScoreBreakdown:
    """Compute a 0-100 data quality score across 4 dimensions."""
    if df.empty or df.shape[1] == 0:
        return QualityScoreBreakdown(
            completeness=0.0,
            uniqueness=0.0,
            validity=0.0,
            consistency=0.0,
            overall_score=0.0,
        )

    schema_map = {s.name: s for s in schemas}

    # 1. Completeness (exclude intentionally sparse columns such as termination_date)
    required_cols = [c for c in df.columns if "termination" not in str(c).lower()]
    if not required_cols:
        required_cols = list(df.columns)
    completeness = float(df[required_cols].notna().mean().mean() * 100.0)

    # 2. Uniqueness
    dup_rate = float(df.duplicated().mean())
    uniqueness = (1.0 - dup_rate) * 100.0

    # 3. Validity (format + range checks on non-null values)
    validity_checks: List[float] = []
    consistency_checks: List[float] = []

    for col in df.columns:
        sch = schema_map.get(str(col))
        non_null = df[col].dropna()
        if non_null.empty or sch is None:
            continue

        as_str = non_null.astype(str).str.strip()
        if sch.semantic_type == "EMAIL":
            validity_checks.append(float(as_str.apply(lambda x: bool(EMAIL_RE.match(x))).mean()))
        elif sch.semantic_type == "PHONE":
            # Valid 10-digit Indian/standard phone without leading '-' or junk
            valid_phone = as_str.str.replace(r"\.0$", "", regex=True).apply(
                lambda x: bool(re.match(r"^[6-9]\d{9}$", x))
            )
            validity_checks.append(float(valid_phone.mean()))
        elif sch.semantic_type == "POSTCODE":
            validity_checks.append(float(as_str.apply(lambda x: bool(POSTCODE_RE.match(x))).mean()))
        elif sch.semantic_type == "DATE":
            validity_checks.append(float(as_str.apply(lambda x: bool(DATE_RE.match(x))).mean()))
            # Consistency: uniform ISO YYYY-MM-DD format
            iso_ratio = float(as_str.str.match(r"^\d{4}-\d{2}-\d{2}$").mean())
            consistency_checks.append(iso_ratio)
        elif sch.expected_range is not None:
            num = pd.to_numeric(non_null, errors="coerce")
            valid_num = num.notna()
            if "min" in sch.expected_range:
                valid_num = valid_num & (num >= sch.expected_range["min"])
            if "max" in sch.expected_range:
                valid_num = valid_num & (num <= sch.expected_range["max"])
            validity_checks.append(float(valid_num.mean()))

        if sch.allowed_values:
            in_vocab = as_str.isin(sch.allowed_values)
            consistency_checks.append(float(in_vocab.mean()))
        elif sch.semantic_type in {"CATEGORICAL", "TEXT"}:
            # Case/whitespace consistency
            if as_str.nunique() > 0:
                case_ratio = as_str.str.lower().nunique() / as_str.nunique()
                consistency_checks.append(float(min(1.0, case_ratio)))

    # Cross-column temporal consistency
    if "hire_date" in df.columns and "termination_date" in df.columns:
        hd = pd.to_datetime(df["hire_date"], dayfirst=True, errors="coerce")
        td = pd.to_datetime(df["termination_date"], dayfirst=True, errors="coerce")
        both = hd.notna() & td.notna()
        if both.any():
            consistency_checks.append(float((td[both] >= hd[both]).mean()))

    validity = float(sum(validity_checks) / len(validity_checks) * 100.0) if validity_checks else 100.0
    consistency = float(sum(consistency_checks) / len(consistency_checks) * 100.0) if consistency_checks else 100.0

    overall = 0.25 * completeness + 0.20 * uniqueness + 0.30 * validity + 0.25 * consistency
    return QualityScoreBreakdown(
        completeness=round(completeness, 2),
        uniqueness=round(uniqueness, 2),
        validity=round(validity, 2),
        consistency=round(consistency, 2),
        overall_score=round(overall, 2),
    )
