"""Transformation engine: scaling, encoding, normalization, and feature extraction."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler


def extract_domain_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Extract clean, non-invasive derived features when applicable."""
    work = df.copy()
    extracted: List[str] = []

    if "hire_date" in work.columns:
        hd = pd.to_datetime(work["hire_date"], errors="coerce")
        if hd.notna().any():
            if "termination_date" in work.columns:
                td = pd.to_datetime(work["termination_date"], errors="coerce")
                ref_end = td.fillna(pd.Timestamp("2026-12-10"))
                tenure = (ref_end - hd).dt.days.clip(lower=0)
                work["tenure_days"] = tenure.fillna(0).astype(int)
                work["is_active"] = td.isna().astype(int)
                extracted.extend(["tenure_days", "is_active"])
            else:
                work["hire_year"] = hd.dt.year.fillna(0).astype(int)
                extracted.append("hire_year")

    return work, extracted


def build_transformed_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Scale numeric features (RobustScaler) and one-hot encode low-cardinality categoricals."""
    if df.empty:
        return df.copy()

    num_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if not pd.api.types.is_bool_dtype(df[c].dtype)
    ]
    cat_cols = [
        c
        for c in df.select_dtypes(include=["object", "category", "string"]).columns
        if 1 < df[c].dropna().nunique() <= 20
        and not any(tok in str(c).lower() for tok in ["id", "name", "email", "phone", "date", "postcode"])
    ]

    if not num_cols and not cat_cols:
        return pd.DataFrame(index=df.index)

    transformers = []
    if num_cols:
        transformers.append(("num", RobustScaler(), num_cols))
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols))

    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    work = df.copy()
    for c in num_cols:
        work[c] = work[c].fillna(work[c].median() if work[c].notna().any() else 0.0)
    for c in cat_cols:
        work[c] = work[c].fillna("MISSING").astype(str)

    transformed_arr = ct.fit_transform(work)
    feature_names = ct.get_feature_names_out()
    return pd.DataFrame(transformed_arr, columns=feature_names, index=df.index)
