"""Rule-based validation: email, phone, postcode, numeric ranges, categoricals, temporal logic."""

from __future__ import annotations

import re
from typing import List

import pandas as pd

from src.common.schemas import ExpectedColumnSchema, RuleViolation
from src.module1_profiling.metadata_engine import DATE_RE, EMAIL_RE, POSTCODE_RE


PHONE_VALID_RE = re.compile(r"^[6-9]\d{9}$|^\+?\d{10,15}$")


def run_rule_validation(
    df: pd.DataFrame,
    schemas: List[ExpectedColumnSchema],
) -> List[RuleViolation]:
    """Validate dataset against schema format, range, categorical, and cross-column rules."""
    violations: List[RuleViolation] = []
    n_rows = max(len(df), 1)
    schema_map = {s.name: s for s in schemas}

    # Duplicate check
    if not df.empty:
        dup_mask = df.duplicated()
        if dup_mask.any():
            cnt = int(dup_mask.sum())
            violations.append(
                RuleViolation(
                    rule_name="no_exact_duplicates",
                    column=None,
                    severity="HIGH",
                    violation_count=cnt,
                    violation_pct=round((cnt / n_rows) * 100.0, 3),
                    sample_indices=df.index[dup_mask].tolist()[:10],
                    message=f"Found {cnt} exact duplicate rows.",
                )
            )

    for col in df.columns:
        sch = schema_map.get(str(col))
        if sch is None:
            continue

        series = df[col]
        non_null = series.dropna()

        # Non-nullable completeness rule
        if not sch.nullable and series.isna().any():
            null_cnt = int(series.isna().sum())
            pct = round((null_cnt / n_rows) * 100.0, 3)
            severity = "HIGH" if pct > 5.0 else "LOW"
            violations.append(
                RuleViolation(
                    rule_name="required_non_null",
                    column=col,
                    severity=severity,
                    violation_count=null_cnt,
                    violation_pct=pct,
                    sample_indices=df.index[series.isna()].tolist()[:10],
                    message=f"Column '{col}' has {null_cnt} missing values ({pct}%).",
                )
            )

        if non_null.empty:
            continue

        as_str = non_null.astype(str).str.strip()

        if sch.semantic_type == "EMAIL":
            bad_mask = ~as_str.apply(lambda x: bool(EMAIL_RE.match(x)))
            if bad_mask.any():
                cnt = int(bad_mask.sum())
                violations.append(
                    RuleViolation(
                        rule_name="valid_email_format",
                        column=col,
                        severity="CRITICAL",
                        violation_count=cnt,
                        violation_pct=round((cnt / n_rows) * 100.0, 3),
                        sample_indices=non_null.index[bad_mask].tolist()[:10],
                        message=f"Column '{col}' has {cnt} invalid email addresses.",
                    )
                )

        elif sch.semantic_type == "PHONE":
            cleaned = as_str.str.replace(r"\.0$", "", regex=True)
            bad_mask = ~cleaned.apply(lambda x: bool(PHONE_VALID_RE.match(x)))
            if bad_mask.any():
                cnt = int(bad_mask.sum())
                violations.append(
                    RuleViolation(
                        rule_name="valid_phone_format",
                        column=col,
                        severity="HIGH",
                        violation_count=cnt,
                        violation_pct=round((cnt / n_rows) * 100.0, 3),
                        sample_indices=non_null.index[bad_mask].tolist()[:10],
                        message=f"Column '{col}' has {cnt} invalid phone numbers.",
                    )
                )

        elif sch.semantic_type == "POSTCODE":
            cleaned = as_str.str.replace(r"\.0$", "", regex=True)
            bad_mask = ~cleaned.apply(lambda x: bool(POSTCODE_RE.match(x)))
            if bad_mask.any():
                cnt = int(bad_mask.sum())
                violations.append(
                    RuleViolation(
                        rule_name="valid_postcode_format",
                        column=col,
                        severity="MEDIUM",
                        violation_count=cnt,
                        violation_pct=round((cnt / n_rows) * 100.0, 3),
                        sample_indices=non_null.index[bad_mask].tolist()[:10],
                        message=f"Column '{col}' has {cnt} invalid postcodes.",
                    )
                )

        elif sch.semantic_type == "DATE":
            bad_mask = ~as_str.apply(lambda x: bool(DATE_RE.match(x)))
            if bad_mask.any():
                cnt = int(bad_mask.sum())
                violations.append(
                    RuleViolation(
                        rule_name="valid_date_format",
                        column=col,
                        severity="HIGH",
                        violation_count=cnt,
                        violation_pct=round((cnt / n_rows) * 100.0, 3),
                        sample_indices=non_null.index[bad_mask].tolist()[:10],
                        message=f"Column '{col}' has {cnt} unparseable dates.",
                    )
                )

        if sch.expected_range is not None and sch.semantic_type not in {"PHONE", "POSTCODE"}:
            num = pd.to_numeric(non_null, errors="coerce")
            bad_mask = num.isna()
            if "min" in sch.expected_range:
                bad_mask = bad_mask | (num < sch.expected_range["min"])
            if "max" in sch.expected_range:
                bad_mask = bad_mask | (num > sch.expected_range["max"])
            if bad_mask.any():
                cnt = int(bad_mask.sum())
                violations.append(
                    RuleViolation(
                        rule_name="numeric_range_bounds",
                        column=col,
                        severity="HIGH",
                        violation_count=cnt,
                        violation_pct=round((cnt / n_rows) * 100.0, 3),
                        sample_indices=non_null.index[bad_mask].tolist()[:10],
                        message=f"Column '{col}' has {cnt} values outside range {sch.expected_range}.",
                    )
                )

        if sch.allowed_values:
            bad_mask = ~as_str.isin(sch.allowed_values)
            if bad_mask.any():
                cnt = int(bad_mask.sum())
                violations.append(
                    RuleViolation(
                        rule_name="categorical_vocabulary",
                        column=col,
                        severity="MEDIUM",
                        violation_count=cnt,
                        violation_pct=round((cnt / n_rows) * 100.0, 3),
                        sample_indices=non_null.index[bad_mask].tolist()[:10],
                        message=f"Column '{col}' has {cnt} non-canonical category values.",
                    )
                )

    # Cross-column temporal consistency
    if "hire_date" in df.columns and "termination_date" in df.columns:
        hd = pd.to_datetime(df["hire_date"], errors="coerce")
        td = pd.to_datetime(df["termination_date"], errors="coerce")
        bad_temp = hd.notna() & td.notna() & (td < hd)
        if bad_temp.any():
            cnt = int(bad_temp.sum())
            violations.append(
                RuleViolation(
                    rule_name="temporal_order_hire_before_termination",
                    column="termination_date",
                    severity="CRITICAL",
                    violation_count=cnt,
                    violation_pct=round((cnt / n_rows) * 100.0, 3),
                    sample_indices=df.index[bad_temp].tolist()[:10],
                    message=f"Found {cnt} rows where termination_date precedes hire_date.",
                )
            )

    return violations
