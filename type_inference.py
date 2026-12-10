"""Backwards-compatible semantic type inference module."""

from src.module1_profiling.metadata_engine import infer_semantic_type


def infer_column_type(column_name, series):
    """Infer the semantic type of a dataset column."""
    return infer_semantic_type(column_name, series)
