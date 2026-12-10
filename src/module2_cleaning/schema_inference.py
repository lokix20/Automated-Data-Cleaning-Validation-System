"""Schema inference engine: expected types, ranges, formats, and allowed categories."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.common.config import CleaningConfig
from src.common.schemas import ExpectedColumnSchema, ProfilingReport
from src.module1_profiling.metadata_engine import detect_pii, infer_column_dtype, infer_semantic_type


FORMAT_BY_SEMANTIC = {
    "EMAIL": "RFC-5322 email (user@domain.tld)",
    "PHONE": "10-digit mobile/phone number",
    "DATE": "ISO-8601 date (YYYY-MM-DD)",
    "POSTCODE": "6-digit postal code",
}


def infer_expected_schema(
    df: pd.DataFrame,
    config: Optional[CleaningConfig] = None,
    profiling_report: Optional[ProfilingReport] = None,
) -> List[ExpectedColumnSchema]:
    """Infer expected schema rules (types, ranges, formats, allowed categories)."""
    cfg = config or CleaningConfig()
    profile_map = {}
    if profiling_report is not None:
        profile_map = {cp.name: cp for cp in profiling_report.column_profiles}

    schemas: List[ExpectedColumnSchema] = []
    for col in df.columns:
        series = df[col]
        prof = profile_map.get(str(col))
        semantic_type = prof.semantic_type if prof else infer_semantic_type(str(col), series)
        expected_dtype = prof.inferred_type if prof else infer_column_dtype(series)
        pii = prof.pii if prof else detect_pii(str(col), semantic_type, series)[0]

        expected_format = FORMAT_BY_SEMANTIC.get(semantic_type)
        expected_range: Optional[Dict[str, float]] = None

        col_lower = str(col).lower()
        if col_lower in cfg.domain_ranges:
            dr = cfg.domain_ranges[col_lower]
            rng: Dict[str, float] = {}
            if "min" in dr:
                rng["min"] = float(dr["min"])
            if "max" in dr:
                rng["max"] = float(dr["max"])
            if rng:
                expected_range = rng
            if "pattern" in dr and not expected_format:
                expected_format = f"regex:{dr['pattern']}"
        elif semantic_type == "NUMERIC" and pd.api.types.is_numeric_dtype(series.dtype):
            clean_num = pd.to_numeric(series, errors="coerce").dropna()
            if len(clean_num) >= 10:
                q1 = float(clean_num.quantile(0.25))
                q3 = float(clean_num.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    lower = q1 - cfg.outlier_iqr_multiplier * iqr
                    upper = q3 + cfg.outlier_iqr_multiplier * iqr
                    if (clean_num >= 0).mean() > 0.95:
                        lower = max(0.0, lower)
                    expected_range = {"min": round(lower, 4), "max": round(upper, 4)}

        allowed_values: Optional[List[str]] = None
        if col_lower in cfg.categorical_aliases:
            allowed_values = sorted(set(cfg.categorical_aliases[col_lower].values()))
        elif semantic_type == "CATEGORICAL":
            non_null = series.dropna().astype(str).str.strip()
            if 1 < non_null.nunique() <= 20:
                allowed_values = sorted(non_null.unique().tolist())

        # Columns with very low raw missingness are expected non-null after cleaning
        nullable = bool(series.isna().mean() > 0.25 or "termination" in col_lower)

        schemas.append(
            ExpectedColumnSchema(
                name=str(col),
                semantic_type=semantic_type,
                expected_dtype=expected_dtype,
                pii=pii,
                nullable=nullable,
                expected_format=expected_format,
                expected_range=expected_range,
                allowed_values=allowed_values,
            )
        )

    return schemas
