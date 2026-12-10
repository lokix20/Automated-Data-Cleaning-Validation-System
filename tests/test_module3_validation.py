"""Unit and integration tests for Module 3: AI Validation, Anomaly Detection & Rule Engine."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import PipelineConfig
from src.module2_cleaning import clean_dataset
from src.module3_validation import NLPColumnClassifier, validate_dataset


def test_nlp_classifier_detects_mislabeled_column():
    df = pd.DataFrame(
        {
            "email": ["9876543210", "9123456789", "9988776655", "9012345678"],
            "salary": [50000.0, 60000.0, 70000.0, 80000.0],
        }
    )
    clf = NLPColumnClassifier(mislabeled_confidence=0.50)
    results = clf.analyze_dataframe(df)
    by_col = {r.column: r for r in results}
    assert by_col["email"].header_predicted_type == "EMAIL"
    assert by_col["email"].value_inferred_type == "PHONE"
    assert by_col["email"].is_mislabeled is True
    assert by_col["salary"].is_mislabeled is False


def test_validate_cleaned_hr_dataset_passes_with_metrics(tmp_path: Path):
    cleaned_df, cleaning_log = clean_dataset("data/hr_dataset.csv", output_dir=tmp_path / "clean")
    raw_df = pd.read_csv("data/hr_dataset.csv")

    report = validate_dataset(
        cleaned_df,
        output_dir=tmp_path / "val",
        schemas=cleaning_log.inferred_schema,
        reference_data=raw_df,
        generate_plots=True,
    )

    assert (tmp_path / "val" / "validation_report.json").exists()
    assert report.gatekeeper_status in {"PASS", "WARN"}
    assert report.overall_health_score >= 70.0
    assert len(report.anomaly_detection) == 3
    model_names = {m.model_name for m in report.anomaly_detection}
    assert model_names == {"IsolationForest", "LocalOutlierFactor", "PyTorchAutoencoder"}
    assert len(report.evaluation_metrics) == 4
    assert "roc_curves" in report.visualizations
    assert Path(report.visualizations["roc_curves"]).exists()
    assert len(report.data_drift) >= 1


def test_validate_detects_critical_violations_and_drift(tmp_path: Path):
    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame({"salary": rng.normal(50000, 5000, 100)})
    bad_df = pd.DataFrame(
        {
            "email": ["bad-email"] * 60,
            "salary": rng.normal(120000, 5000, 60),
        }
    )
    cfg = PipelineConfig()
    report = validate_dataset(
        bad_df,
        output_dir=tmp_path,
        config=cfg,
        reference_data=ref_df,
        generate_plots=False,
    )
    assert report.severity_counts["CRITICAL"] >= 1
    assert report.gatekeeper_status == "FAIL"
    assert any(d.drift_detected for d in report.data_drift)
