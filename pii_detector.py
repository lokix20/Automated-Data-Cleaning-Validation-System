"""Backwards-compatible PII detection module."""

from src.module1_profiling.metadata_engine import detect_pii as _detect_pii_detailed


def detect_pii(column_name, semantic_type, series=None):
    """Determine whether a column contains personally identifiable information."""
    is_pii, _ = _detect_pii_detailed(column_name, semantic_type, series=series)
    return is_pii
