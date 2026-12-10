"""Unit and integration tests for Module 1: Profiling & Metadata Intelligence."""

from pathlib import Path

import pandas as pd

from src.module1_profiling import (
    detect_mixed_types,
    detect_pii,
    infer_column_dtype,
    infer_semantic_type,
    profile_dataset,
)


def test_metadata_and_mixed_type_detection():
    s_mixed = pd.Series(["123", "ABC123", "456", "9999999"])
    is_mixed, breakdown = detect_mixed_types(s_mixed)
    assert is_mixed is True
    assert "int_str" in breakdown
    assert "alnum_str" in breakdown

    s_email = pd.Series(["a@test.com", "b@example.org", "c@corp.io"])
    assert infer_semantic_type("contact_info", s_email) == "EMAIL"
    is_pii, reasons = detect_pii("contact_info", "EMAIL", s_email)
    assert is_pii is True
    assert len(reasons) >= 1

    s_bool = pd.Series(["true", "false", "true"])
    assert infer_column_dtype(s_bool) == "boolean"


def test_profile_hr_dataset_and_visualizations(tmp_path: Path):
    report = profile_dataset(
        "data/hr_dataset.csv",
        output_dir=tmp_path,
        generate_plots=True,
    )
    assert report.rows == 1015
    assert report.columns == 13
    assert report.duplicate_rows == 15
    assert "email" in report.pii_columns
    assert "phone" in report.pii_columns
    assert "name" in report.pii_columns
    assert "postcode" in report.suspicious_columns
    assert (tmp_path / "profiling_report.json").exists()
    assert "missing_heatmap" in report.visualizations
    assert Path(report.visualizations["missing_heatmap"]).exists()
    assert Path(report.visualizations["correlation_heatmap"]).exists()


def test_profile_generic_retail_dataset(tmp_path: Path):
    df = pd.DataFrame(
        {
            "order_id": ["ORD001", "ORD002", "ORD003", "ORD004"],
            "customer_email": ["x@shop.com", "y@shop.com", None, "z@shop.com"],
            "amount": [120.5, 45.0, 9999.0, 60.0],
            "order_date": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
            "region": ["North", "north", "South", "West"],
        }
    )
    report = profile_dataset(df, output_dir=tmp_path, dataset_name="retail_orders", generate_plots=False)
    assert report.dataset_name == "retail_orders"
    assert "customer_email" in report.pii_columns
    assert "region" in report.suspicious_columns  # case variance
