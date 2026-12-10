"""Metadata extraction engine: type inference, semantic classification, mixed types, PII."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
PHONE_RE = re.compile(r"^[\+\-\s\(\)]*\d[\d\-\s\(\)]{6,15}\d$")
DATE_RE = re.compile(
    r"^(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})([ T]\d{2}:\d{2}(:\d{2})?)?$"
)
POSTCODE_RE = re.compile(r"^(\d{5,6}|[A-Za-z]\d[A-Za-z][ -]?\d[A-Za-z]\d|[A-Za-z]{1,2}\d[A-Za-z\d]?\s?\d[A-Za-z]{2})$")
ID_RE = re.compile(r"^[A-Za-z]{1,6}[-_]?\d{2,}$")
INT_STR_RE = re.compile(r"^[+-]?\d+$")
FLOAT_STR_RE = re.compile(r"^[+-]?\d+\.\d+$")
BOOL_STR_SET = {"true", "false", "yes", "no", "0", "1", "y", "n"}

DEFAULT_PII_KEYWORDS = {
    "name",
    "full_name",
    "employee_name",
    "first_name",
    "last_name",
    "email",
    "phone",
    "mobile",
    "address",
    "postcode",
    "zip",
    "ssn",
    "pan",
    "aadhaar",
    "dob",
    "birth_date",
}


def _classify_value_shape(val: object) -> str:
    if isinstance(val, (bool, np.bool_)):
        return "boolean"
    if isinstance(val, (int, np.integer)):
        return "integer"
    if isinstance(val, (float, np.floating)):
        return "float"
    text = str(val).strip()
    if not text:
        return "empty"
    if text.lower() in {"true", "false"}:
        return "boolean_str"
    if INT_STR_RE.match(text):
        return "int_str"
    if FLOAT_STR_RE.match(text):
        return "float_str"
    if DATE_RE.match(text):
        return "date_str"
    if EMAIL_RE.match(text):
        return "email_str"
    if text.isalpha():
        return "alpha_str"
    if text.isalnum():
        return "alnum_str"
    return "other_str"


def detect_mixed_types(series: pd.Series, sample_size: int = 500) -> Tuple[bool, Dict[str, int]]:
    """Detect whether a column mixes incompatible value representations."""
    non_null = series.dropna()
    if non_null.empty:
        return False, {}

    if len(non_null) > sample_size:
        non_null = non_null.sample(n=sample_size, random_state=42)

    counts = Counter(_classify_value_shape(v) for v in non_null)
    breakdown = dict(counts)

    # Numeric pandas series are homogeneous unless NaN mixed with weird objects
    if pd.api.types.is_numeric_dtype(series.dtype):
        return False, breakdown

    # Normalize compatible numeric shapes together
    normalized_groups = set()
    for shape, cnt in counts.items():
        if cnt == 0:
            continue
        if shape in {"integer", "float", "int_str", "float_str"}:
            normalized_groups.add("numeric_like")
        elif shape in {"alpha_str", "alnum_str", "other_str"}:
            # Distinguish pure numeric strings vs alphanumeric codes vs general text
            normalized_groups.add(shape)
        else:
            normalized_groups.add(shape)

    # Mixed if we see both numeric_like and non-numeric strings (e.g. '123' and 'ABC123')
    # or >= 2 genuinely incompatible structural categories with meaningful counts
    significant = {k for k, v in counts.items() if v >= 1}
    if "int_str" in significant and ("alnum_str" in significant or "alpha_str" in significant or "other_str" in significant):
        return True, breakdown
    if "numeric_like" in normalized_groups and len(normalized_groups) > 1:
        return True, breakdown
    if "date_str" in significant and len(significant - {"date_str"}) >= 1:
        return True, breakdown
    if "email_str" in significant and len(significant - {"email_str"}) >= 1:
        return True, breakdown

    return False, breakdown


def infer_column_dtype(series: pd.Series) -> str:
    """Infer logical data type of a column beyond raw pandas object dtype."""
    non_null = series.dropna()
    if non_null.empty:
        return "empty"
    if pd.api.types.is_bool_dtype(series.dtype):
        return "boolean"
    if pd.api.types.is_integer_dtype(series.dtype):
        return "integer"
    if pd.api.types.is_float_dtype(series.dtype):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return "datetime"

    as_str = non_null.astype(str).str.strip()
    lower_vals = set(as_str.str.lower().unique())
    if lower_vals and lower_vals.issubset(BOOL_STR_SET) and len(lower_vals) <= 4:
        return "boolean"

    num_ratio = as_str.str.match(r"^[+-]?\d+(\.\d+)?$").mean()
    if num_ratio >= 0.90:
        has_dot = as_str.str.contains(r"\.", regex=True).any()
        return "float" if has_dot else "integer"

    date_ratio = as_str.apply(lambda x: bool(DATE_RE.match(x))).mean()
    if date_ratio >= 0.80:
        return "datetime"

    mixed, _ = detect_mixed_types(series)
    if mixed:
        return "mixed"

    return "string"


def infer_semantic_type(column_name: str, series: pd.Series) -> str:
    """Infer semantic meaning of a column using both header signals and value patterns."""
    name = column_name.lower().strip()
    non_null = series.dropna()
    sample = non_null.astype(str).str.strip().head(200)

    # Strong value-based pattern checks first (handles mislabeled or generic headers)
    if not sample.empty:
        email_ratio = sample.apply(lambda x: bool(EMAIL_RE.match(x))).mean()
        if email_ratio >= 0.60:
            return "EMAIL"

        date_ratio = sample.apply(lambda x: bool(DATE_RE.match(x))).mean()
        if date_ratio >= 0.70:
            return "DATE"

    # Header-based semantic cues validated with value checks
    if any(tok in name for tok in ["email", "e-mail", "mail"]):
        return "EMAIL"
    if any(tok in name for tok in ["phone", "mobile", "contact_no", "tel"]):
        return "PHONE"
    if any(tok in name for tok in ["date", "dob", "timestamp", "created_at", "updated_at"]):
        return "DATE"
    if any(tok in name for tok in ["postcode", "postal", "zipcode", "zip_code", "pincode"]):
        return "POSTCODE"
    if name == "id" or name.endswith("_id") or name.startswith("id_") or "identifier" in name:
        return "ID"
    if name in {"name", "full_name", "employee_name", "first_name", "last_name", "customer_name"}:
        return "NAME"

    # Value-based fallback for IDs, phones, postcodes, numeric, categorical, text
    if not sample.empty:
        id_ratio = sample.apply(lambda x: bool(ID_RE.match(x))).mean()
        if id_ratio >= 0.80 and non_null.nunique() / max(len(non_null), 1) > 0.7:
            return "ID"

        if pd.api.types.is_bool_dtype(series.dtype):
            return "BOOLEAN"

        if pd.api.types.is_numeric_dtype(series.dtype):
            # Check if numeric values look like 10-digit Indian phone numbers (or negative-prefixed)
            digits_only = sample.str.lstrip("-")
            if (digits_only.str.match(r"^[6-9]\d{9}$")).mean() >= 0.70:
                return "PHONE"
            return "NUMERIC"

        if infer_column_dtype(series) in {"integer", "float"}:
            return "NUMERIC"

        unique_ratio = non_null.nunique() / max(len(non_null), 1)
        if non_null.nunique() <= 30 or unique_ratio <= 0.10:
            return "CATEGORICAL"

    if pd.api.types.is_numeric_dtype(series.dtype):
        return "NUMERIC"

    return "TEXT"


def detect_pii(
    column_name: str,
    semantic_type: str,
    series: Optional[pd.Series] = None,
    pii_keywords: Optional[List[str]] = None,
) -> Tuple[bool, List[str]]:
    """Detect whether a column likely contains PII, returning (is_pii, reasons)."""
    reasons: List[str] = []
    name = column_name.lower().strip()
    keywords = set(k.lower() for k in (pii_keywords or DEFAULT_PII_KEYWORDS))

    if semantic_type in {"EMAIL", "PHONE", "NAME"}:
        reasons.append(f"semantic_type={semantic_type}")

    if name in keywords or any(kw in name for kw in {"email", "phone", "mobile", "ssn", "aadhaar", "pan_no", "passport"}):
        reasons.append(f"column_name_match={name}")

    if series is not None:
        sample = series.dropna().astype(str).str.strip().head(200)
        if not sample.empty:
            if sample.apply(lambda x: bool(EMAIL_RE.match(x))).mean() >= 0.25:
                reasons.append("email_pattern_in_values")
            if sample.str.lstrip("-").apply(lambda x: bool(re.match(r"^[6-9]\d{9}$", x))).mean() >= 0.25:
                reasons.append("phone_pattern_in_values")

    # Deduplicate reasons while preserving order
    unique_reasons = list(dict.fromkeys(reasons))
    return len(unique_reasons) > 0, unique_reasons
