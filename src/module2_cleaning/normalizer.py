"""Data normalization & deduplication: fuzzy matching, strings, dates, phones, categories."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.common.config import CleaningConfig
from src.common.schemas import ExpectedColumnSchema
from src.module1_profiling.metadata_engine import EMAIL_RE, POSTCODE_RE


def remove_exact_and_fuzzy_duplicates(
    df: pd.DataFrame,
    drop_exact: bool = True,
    enable_fuzzy: bool = True,
    similarity_threshold: float = 0.92,
    key_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Remove exact duplicates and near-duplicate rows using blocked SequenceMatcher."""
    work = df.copy()
    exact_removed = 0
    fuzzy_removed = 0

    if drop_exact and not work.empty:
        before = len(work)
        work = work.drop_duplicates().reset_index(drop=True)
        exact_removed = before - len(work)

    if enable_fuzzy and len(work) > 1:
        # Select representative text/identifier columns for fuzzy record comparison
        if key_columns:
            cols = [c for c in key_columns if c in work.columns]
        else:
            cols = [
                c
                for c in work.columns
                if not pd.api.types.is_numeric_dtype(work[c].dtype)
                and "termination" not in c.lower()
            ][:5]

        if cols:
            signatures = (
                work[cols]
                .fillna("")
                .astype(str)
                .apply(lambda row: " | ".join(v.strip().lower() for v in row), axis=1)
                .tolist()
            )
            # ID-aware blocking: if primary key is an ID column, only fuzzy-match within same/missing ID
            first_col_name = cols[0].lower()
            is_id_primary = first_col_name == "id" or first_col_name.endswith("_id") or first_col_name.startswith("id_")
            first_col_vals = work[cols[0]].fillna("").astype(str).str.strip().str.lower().tolist()
            second_col_vals = (
                work[cols[1]].fillna("").astype(str).str.strip().str.lower().tolist()
                if len(cols) > 1
                else [""] * len(work)
            )
            blocks: Dict[str, List[int]] = {}
            for idx, (k1, k2) in enumerate(zip(first_col_vals, second_col_vals)):
                if k1:
                    blocks.setdefault(f"k1:{k1}", []).append(idx)
                if not is_id_primary and k2:
                    blocks.setdefault(f"k2:{k2[:6]}", []).append(idx)

            to_drop = set()
            checked_pairs = set()
            for indices in blocks.values():
                if len(indices) < 2 or len(indices) > 100:
                    continue
                for i_pos in range(len(indices)):
                    idx_a = indices[i_pos]
                    if idx_a in to_drop:
                        continue
                    sig_a = signatures[idx_a]
                    for j_pos in range(i_pos + 1, len(indices)):
                        idx_b = indices[j_pos]
                        if idx_b in to_drop:
                            continue
                        pair = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                        if pair in checked_pairs:
                            continue
                        checked_pairs.add(pair)
                        sig_b = signatures[idx_b]
                        if abs(len(sig_a) - len(sig_b)) > 10:
                            continue
                        sm = SequenceMatcher(None, sig_a, sig_b)
                        if sm.quick_ratio() >= similarity_threshold and sm.ratio() >= similarity_threshold:
                            to_drop.add(idx_b)

            if to_drop:
                fuzzy_removed = len(to_drop)
                keep_mask = [i not in to_drop for i in range(len(work))]
                work = work.loc[keep_mask].reset_index(drop=True)

    return work, {"exact_duplicates_removed": exact_removed, "fuzzy_duplicates_removed": fuzzy_removed}


def _normalize_phone_series(series: pd.Series) -> Tuple[pd.Series, int]:
    """Normalize phone numbers (strip leading '-' / country noise) and nullify malformed values."""
    cleaned: List[Optional[str]] = []
    modified_or_quarantined = 0

    for val in series:
        if pd.isna(val):
            cleaned.append(None)
            continue
        raw = str(val).strip()
        if raw.endswith(".0"):
            raw = raw[:-2]
        # Remove leading '-' sign artifact (e.g., '-7841651689') or '+91'
        candidate = raw.lstrip("-")
        digits = re.sub(r"\D", "", candidate)
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        if len(digits) == 11 and digits.startswith("0"):
            digits = digits[1:]

        if len(digits) == 10 and digits[0] in "6789":
            if digits != raw:
                modified_or_quarantined += 1
            cleaned.append(digits)
        else:
            modified_or_quarantined += 1
            cleaned.append(None)

    return pd.Series(cleaned, index=series.index, dtype="object"), modified_or_quarantined


def _normalize_email_series(series: pd.Series) -> Tuple[pd.Series, int]:
    cleaned: List[Optional[str]] = []
    affected = 0
    for val in series:
        if pd.isna(val):
            cleaned.append(None)
            continue
        s = str(val).strip().lower()
        if EMAIL_RE.match(s):
            if s != str(val):
                affected += 1
            cleaned.append(s)
        else:
            affected += 1
            cleaned.append(None)
    return pd.Series(cleaned, index=series.index, dtype="object"), affected


def _normalize_postcode_series(series: pd.Series) -> Tuple[pd.Series, int]:
    cleaned: List[Optional[str]] = []
    affected = 0
    for val in series:
        if pd.isna(val):
            cleaned.append(None)
            continue
        s = str(val).strip()
        if s.endswith(".0"):
            s = s[:-2]
        if POSTCODE_RE.match(s):
            cleaned.append(s)
        else:
            affected += 1
            cleaned.append(None)
    return pd.Series(cleaned, index=series.index, dtype="object"), affected


def _normalize_date_series(series: pd.Series, date_fmt: str = "%Y-%m-%d") -> Tuple[pd.Series, int]:
    parsed = pd.to_datetime(series, dayfirst=True, errors="coerce")
    orig_non_null = series.notna().sum()
    parsed_non_null = parsed.notna().sum()
    invalid_cnt = int(orig_non_null - parsed_non_null)
    formatted = parsed.dt.strftime(date_fmt)
    formatted = formatted.where(parsed.notna(), other=None)
    # Count formatting changes
    changed = int(
        sum(
            1
            for a, b in zip(series, formatted)
            if pd.notna(a) and (b is None or str(a).strip() != str(b))
        )
    )
    return formatted.astype("object"), max(invalid_cnt, changed)


def _normalize_categorical_series(
    series: pd.Series,
    alias_map: Optional[Dict[str, str]] = None,
) -> Tuple[pd.Series, int]:
    """Standardize whitespace, case variants, and configured aliases."""
    aliases = {k.lower().strip(): v for k, v in (alias_map or {}).items()}

    # Build automatic canonical casing map by most frequent variant when no explicit alias matches
    non_null = series.dropna().astype(str).str.strip()
    freq_by_lower: Dict[str, str] = {}
    if not non_null.empty:
        counts = non_null.value_counts()
        best_count: Dict[str, int] = {}
        for val, cnt in counts.items():
            low = re.sub(r"\s+", " ", val.lower())
            if low not in best_count or cnt > best_count[low]:
                best_count[low] = int(cnt)
                freq_by_lower[low] = re.sub(r"\s+", " ", val)

    cleaned: List[Optional[str]] = []
    affected = 0
    for val in series:
        if pd.isna(val):
            cleaned.append(None)
            continue
        s = re.sub(r"\s+", " ", str(val).strip())
        low = s.lower()
        if low in aliases:
            target = aliases[low]
        elif low in freq_by_lower:
            target = freq_by_lower[low]
        else:
            target = s
        if target != str(val):
            affected += 1
        cleaned.append(target)

    return pd.Series(cleaned, index=series.index, dtype="object"), affected


def normalize_and_clean_columns(
    df: pd.DataFrame,
    schemas: List[ExpectedColumnSchema],
    cfg: CleaningConfig,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Apply format, string, date, categorical, range, and cross-column cleaning."""
    work = df.copy()
    step_logs: List[Dict[str, Any]] = []
    schema_map = {s.name: s for s in schemas}

    for col in work.columns:
        sch = schema_map.get(str(col))
        if sch is None:
            continue

        if sch.semantic_type == "PHONE":
            work[col], cnt = _normalize_phone_series(work[col])
            if cnt > 0:
                step_logs.append(
                    {"step": "normalize_phone", "column": col, "action": "Normalized/quarantined phone values", "records_affected": cnt}
                )
        elif sch.semantic_type == "EMAIL":
            work[col], cnt = _normalize_email_series(work[col])
            if cnt > 0:
                step_logs.append(
                    {"step": "normalize_email", "column": col, "action": "Lowercased/quarantined invalid emails", "records_affected": cnt}
                )
        elif sch.semantic_type == "POSTCODE":
            work[col], cnt = _normalize_postcode_series(work[col])
            if cnt > 0:
                step_logs.append(
                    {"step": "normalize_postcode", "column": col, "action": "Validated/quarantined malformed postcodes", "records_affected": cnt}
                )
        elif sch.semantic_type == "DATE":
            work[col], cnt = _normalize_date_series(work[col], cfg.normalize_dates_format)
            if cnt > 0:
                step_logs.append(
                    {"step": "normalize_date", "column": col, "action": f"Standardized dates to {cfg.normalize_dates_format}", "records_affected": cnt}
                )
        elif sch.semantic_type in {"CATEGORICAL", "TEXT", "NAME"}:
            col_aliases = cfg.categorical_aliases.get(str(col).lower())
            work[col], cnt = _normalize_categorical_series(work[col], col_aliases)
            if cnt > 0:
                step_logs.append(
                    {"step": "normalize_text_categorical", "column": col, "action": "Standardized whitespace, case, and aliases", "records_affected": cnt}
                )

        # Numeric range & outlier handling
        if sch.semantic_type == "NUMERIC" or pd.api.types.is_numeric_dtype(work[col].dtype):
            if sch.semantic_type in {"PHONE", "POSTCODE"}:
                continue
            num_series = pd.to_numeric(work[col], errors="coerce")
            fixed_cnt = 0

            if sch.expected_range:
                min_v = sch.expected_range.get("min")
                max_v = sch.expected_range.get("max")
                if min_v is not None:
                    mask = num_series < min_v
                    if mask.any():
                        fixed_cnt += int(mask.sum())
                        # Negative values in strictly non-negative fields like absenteeism or out-of-range scores -> set NaN for ML imputation
                        num_series = num_series.where(~mask, other=np.nan)
                if max_v is not None:
                    mask = num_series > max_v
                    if mask.any():
                        fixed_cnt += int(mask.sum())
                        num_series = num_series.where(~mask, other=np.nan)

            if cfg.outlier_handling in {"clip", "nullify_and_impute"}:
                obs = num_series.dropna()
                if len(obs) >= 10:
                    q1 = float(obs.quantile(0.25))
                    q3 = float(obs.quantile(0.75))
                    iqr = q3 - q1
                    if iqr > 0:
                        lo = q1 - cfg.outlier_iqr_multiplier * iqr
                        hi = q3 + cfg.outlier_iqr_multiplier * iqr
                        if sch.expected_range and "min" in sch.expected_range:
                            lo = max(lo, sch.expected_range["min"])
                        if sch.expected_range and "max" in sch.expected_range:
                            hi = min(hi, sch.expected_range["max"])
                        out_mask = (num_series < lo) | (num_series > hi)
                        if out_mask.any():
                            fixed_cnt += int(out_mask.sum())
                            if cfg.outlier_handling == "clip":
                                num_series = num_series.clip(lower=lo, upper=hi)
                            else:
                                num_series = num_series.where(~out_mask, other=np.nan)

            work[col] = num_series
            if fixed_cnt > 0:
                step_logs.append(
                    {
                        "step": "range_and_outlier_fix",
                        "column": col,
                        "action": f"Handled out-of-range/outlier values ({cfg.outlier_handling})",
                        "records_affected": fixed_cnt,
                    }
                )

    # Cross-column temporal consistency: termination_date >= hire_date (or general start_date <= end_date)
    if "hire_date" in work.columns and "termination_date" in work.columns:
        hd = pd.to_datetime(work["hire_date"], errors="coerce")
        td = pd.to_datetime(work["termination_date"], errors="coerce")
        bad_temporal = hd.notna() & td.notna() & (td < hd)
        if bad_temporal.any():
            cnt = int(bad_temporal.sum())
            work.loc[bad_temporal, "termination_date"] = None
            step_logs.append(
                {
                    "step": "temporal_consistency_fix",
                    "column": "termination_date",
                    "action": "Nullified termination_date earlier than hire_date",
                    "records_affected": cnt,
                }
            )

    return work, step_logs
