"""Profiling rule engine: detects suspicious columns, format inconsistencies, and PII."""

from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from src.common.config import ProfilingConfig
from src.common.schemas import ColumnProfile, ProfilingAlert


NON_NEGATIVE_HINTS = {"salary", "age", "absenteeism", "days", "count", "price", "amount", "quantity", "revenue"}


def evaluate_profiling_rules(
    df: pd.DataFrame,
    column_profiles: List[ColumnProfile],
    config: ProfilingConfig,
) -> Tuple[List[ProfilingAlert], List[str]]:
    """Run profiling quality & sensitivity rules over column profiles."""
    alerts: List[ProfilingAlert] = []
    suspicious_columns: List[str] = []

    duplicate_count = int(df.duplicated().sum()) if not df.empty else 0
    if duplicate_count > 0:
        alerts.append(
            ProfilingAlert(
                column=None,
                rule="duplicate_rows",
                severity="MEDIUM",
                message=f"Detected {duplicate_count} exact duplicate rows in raw dataset.",
                details={"duplicate_rows": duplicate_count},
            )
        )

    for prof in column_profiles:
        is_suspicious = False

        if prof.pii:
            alerts.append(
                ProfilingAlert(
                    column=prof.name,
                    rule="pii_detected",
                    severity="HIGH",
                    message=f"Column '{prof.name}' flagged as potential PII ({', '.join(prof.pii_reasons)}).",
                    details={"reasons": prof.pii_reasons, "semantic_type": prof.semantic_type},
                )
            )

        if prof.missing_pct >= config.high_missing_threshold * 100.0:
            alerts.append(
                ProfilingAlert(
                    column=prof.name,
                    rule="high_missing_rate",
                    severity="MEDIUM",
                    message=f"Column '{prof.name}' has {prof.missing_pct:.1f}% missing values.",
                    details={"missing_pct": prof.missing_pct},
                )
            )

        if prof.mixed_type:
            is_suspicious = True
            alerts.append(
                ProfilingAlert(
                    column=prof.name,
                    rule="mixed_types",
                    severity="HIGH",
                    message=f"Column '{prof.name}' contains mixed data representations.",
                    details={"breakdown": prof.mixed_type_breakdown},
                )
            )

        if prof.is_constant:
            is_suspicious = True
            alerts.append(
                ProfilingAlert(
                    column=prof.name,
                    rule="constant_column",
                    severity="LOW",
                    message=f"Column '{prof.name}' has constant values (unique_count={prof.unique_count}).",
                    details={"unique_count": prof.unique_count},
                )
            )

        if prof.format_anomalies:
            is_suspicious = True
            alerts.append(
                ProfilingAlert(
                    column=prof.name,
                    rule="inconsistent_formats",
                    severity="HIGH",
                    message=f"Column '{prof.name}' has format inconsistencies: {'; '.join(prof.format_anomalies)}",
                    details={"anomalies": prof.format_anomalies},
                )
            )

        if prof.numeric_stats is not None:
            col_min = prof.numeric_stats.get("min")
            col_name_lower = prof.name.lower()
            if col_min is not None and col_min < 0 and any(h in col_name_lower for h in NON_NEGATIVE_HINTS):
                is_suspicious = True
                alerts.append(
                    ProfilingAlert(
                        column=prof.name,
                        rule="negative_in_non_negative_column",
                        severity="HIGH",
                        message=f"Column '{prof.name}' contains negative values (min={col_min}).",
                        details={"min": col_min},
                    )
                )

            if prof.outlier_pct_iqr > 2.0:
                is_suspicious = True
                alerts.append(
                    ProfilingAlert(
                        column=prof.name,
                        rule="high_outlier_ratio",
                        severity="MEDIUM",
                        message=f"Column '{prof.name}' has {prof.outlier_pct_iqr:.2f}% IQR outliers.",
                        details={"outlier_count": prof.outlier_count_iqr, "outlier_pct": prof.outlier_pct_iqr},
                    )
                )

        if is_suspicious:
            suspicious_columns.append(prof.name)

    return alerts, suspicious_columns
