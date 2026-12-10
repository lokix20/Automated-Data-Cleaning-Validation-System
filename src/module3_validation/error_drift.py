"""AI-based error detection (impossible values, suspicious patterns) & data drift (PSI, KS)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.common.config import ValidationConfig
from src.common.schemas import DriftResult, ExpectedColumnSchema

PLACEHOLDER_TOKENS = {"na", "n/a", "none", "null", "unknown", "test", "dummy", "123", "9999999", "abc123", "xxx"}


def detect_impossible_values(df: pd.DataFrame, schemas: List[ExpectedColumnSchema]) -> List[Dict[str, Any]]:
    """Detect domain-impossible values and temporal paradoxes."""
    findings: List[Dict[str, Any]] = []
    schema_map = {s.name: s for s in schemas}

    for col in df.columns:
        sch = schema_map.get(str(col))
        if sch is None:
            continue
        col_lower = str(col).lower()
        if pd.api.types.is_numeric_dtype(df[col].dtype) and sch.semantic_type == "NUMERIC":
            s = pd.to_numeric(df[col], errors="coerce")
            if any(h in col_lower for h in ["salary", "age", "absenteeism", "tenure", "price", "quantity"]):
                neg_cnt = int((s < 0).sum())
                if neg_cnt > 0:
                    findings.append(
                        {"column": col, "issue": "negative_physical_quantity", "count": neg_cnt}
                    )
            if "score" in col_lower and sch.expected_range:
                mx = sch.expected_range.get("max")
                mn = sch.expected_range.get("min")
                out_cnt = int(((mx is not None and s > mx) | (mn is not None and s < mn)).sum())
                if out_cnt > 0:
                    findings.append(
                        {"column": col, "issue": "score_out_of_bounds", "count": out_cnt}
                    )

    if "hire_date" in df.columns and "termination_date" in df.columns:
        hd = pd.to_datetime(df["hire_date"], errors="coerce")
        td = pd.to_datetime(df["termination_date"], errors="coerce")
        bad = int((hd.notna() & td.notna() & (td < hd)).sum())
        if bad > 0:
            findings.append(
                {"column": "termination_date", "issue": "termination_before_hire", "count": bad}
            )

    return findings


def detect_suspicious_patterns(df: pd.DataFrame, schemas: List[ExpectedColumnSchema]) -> List[Dict[str, Any]]:
    """Detect synthetic placeholder tokens, invalid string patterns, and shared PII across distinct IDs."""
    findings: List[Dict[str, Any]] = []
    schema_map = {s.name: s for s in schemas}

    for col in df.columns:
        non_null = df[col].dropna().astype(str).str.strip()
        if non_null.empty:
            continue
        low = non_null.str.lower()
        placeholder_hits = int(low.isin(PLACEHOLDER_TOKENS).sum())
        invalid_prefix_hits = int(low.str.startswith("invalid-").sum())
        if placeholder_hits > 0:
            findings.append(
                {"column": col, "pattern": "placeholder_tokens", "count": placeholder_hits}
            )
        if invalid_prefix_hits > 0:
            findings.append(
                {"column": col, "pattern": "explicit_invalid_marker", "count": invalid_prefix_hits}
            )

    # Shared email or phone across distinct ID columns
    id_cols = [s.name for s in schemas if s.semantic_type == "ID" and s.name in df.columns]
    pii_contact_cols = [s.name for s in schemas if s.semantic_type in {"EMAIL", "PHONE"} and s.name in df.columns]
    if id_cols and pii_contact_cols:
        id_col = id_cols[0]
        for pcol in pii_contact_cols:
            sub = df[[id_col, pcol]].dropna()
            if not sub.empty:
                multi_id_contacts = sub.groupby(pcol)[id_col].nunique()
                shared = int((multi_id_contacts > 1).sum())
                if shared > 0:
                    findings.append(
                        {
                            "column": pcol,
                            "pattern": f"shared_{pcol}_across_distinct_{id_col}",
                            "count": shared,
                        }
                    )

    return findings


def _compute_psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> Optional[float]:
    exp = pd.to_numeric(expected, errors="coerce").dropna().to_numpy()
    act = pd.to_numeric(actual, errors="coerce").dropna().to_numpy()
    if len(exp) < 10 or len(act) < 10:
        return None

    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(exp, quantiles))
    if len(edges) < 3:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / len(exp), 1e-6, 1.0)
    act_pct = np.clip(act_counts / len(act), 1e-6, 1.0)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 5)


def detect_data_drift(
    current_df: pd.DataFrame,
    reference_df: Optional[pd.DataFrame],
    cfg: ValidationConfig,
) -> List[DriftResult]:
    """Compare current_df against reference_df using PSI and Kolmogorov-Smirnov tests."""
    if reference_df is None or reference_df.empty or current_df.empty:
        return []

    results: List[DriftResult] = []
    common_cols = [c for c in current_df.columns if c in reference_df.columns]

    for col in common_cols:
        if pd.api.types.is_numeric_dtype(current_df[col].dtype) and pd.api.types.is_numeric_dtype(reference_df[col].dtype):
            if pd.api.types.is_bool_dtype(current_df[col].dtype):
                continue
            ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna()
            cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna()
            if len(ref_vals) < 10 or len(cur_vals) < 10:
                continue

            psi = _compute_psi(ref_vals, cur_vals)
            ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
            drift_detected = bool((psi is not None and psi >= cfg.psi_warn_threshold) or ks_p < cfg.ks_alpha)

            if psi is not None and psi >= cfg.psi_critical_threshold:
                severity = "HIGH"
            elif drift_detected:
                severity = "MEDIUM"
            else:
                severity = "NONE"

            results.append(
                DriftResult(
                    column=str(col),
                    psi=psi,
                    ks_statistic=round(float(ks_stat), 5),
                    ks_pvalue=round(float(ks_p), 5),
                    drift_detected=drift_detected,
                    severity=severity,
                )
            )
        else:
            # Categorical PSI over shared top categories
            ref_s = reference_df[col].dropna().astype(str)
            cur_s = current_df[col].dropna().astype(str)
            if len(ref_s) < 10 or len(cur_s) < 10 or ref_s.nunique() > 50:
                continue
            cats = sorted(set(ref_s.unique()).union(set(cur_s.unique())))
            ref_dist = ref_s.value_counts(normalize=True)
            cur_dist = cur_s.value_counts(normalize=True)
            psi = 0.0
            for cat in cats:
                e = max(float(ref_dist.get(cat, 0.0)), 1e-6)
                a = max(float(cur_dist.get(cat, 0.0)), 1e-6)
                psi += (a - e) * np.log(a / e)
            psi = round(float(psi), 5)
            drift_detected = psi >= cfg.psi_warn_threshold
            severity = "HIGH" if psi >= cfg.psi_critical_threshold else ("MEDIUM" if drift_detected else "NONE")
            results.append(
                DriftResult(
                    column=str(col),
                    psi=psi,
                    ks_statistic=None,
                    ks_pvalue=None,
                    drift_detected=drift_detected,
                    severity=severity,
                )
            )

    return results
