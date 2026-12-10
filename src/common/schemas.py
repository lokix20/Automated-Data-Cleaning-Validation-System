"""Typed Pydantic schemas for Module 1-4 JSON artifacts and schema export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ==============================================================================
# Module 1: Profiling Report Schema
# ==============================================================================


class ColumnProfile(BaseModel):
    name: str
    pandas_dtype: str
    inferred_type: str
    semantic_type: str
    pii: bool
    pii_reasons: List[str] = Field(default_factory=list)
    mixed_type: bool = False
    mixed_type_breakdown: Dict[str, int] = Field(default_factory=dict)
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    cardinality_ratio: float
    is_constant: bool = False
    is_high_cardinality: bool = False
    top_values: List[Dict[str, Any]] = Field(default_factory=list)
    numeric_stats: Optional[Dict[str, Optional[float]]] = None
    outlier_count_iqr: int = 0
    outlier_pct_iqr: float = 0.0
    format_anomalies: List[str] = Field(default_factory=list)


class ProfilingAlert(BaseModel):
    column: Optional[str] = None
    rule: str
    severity: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ProfilingReport(BaseModel):
    report_version: str = "1.0.0"
    generated_at: str
    dataset_name: str
    rows: int
    columns: int
    duplicate_rows: int
    missing_cells: int
    missing_pct_total: float
    missing_matrix_summary: Dict[str, Any] = Field(default_factory=dict)
    correlation_matrix: Dict[str, Dict[str, Optional[float]]] = Field(default_factory=dict)
    pii_columns: List[str] = Field(default_factory=list)
    suspicious_columns: List[str] = Field(default_factory=list)
    column_profiles: List[ColumnProfile] = Field(default_factory=list)
    alerts: List[ProfilingAlert] = Field(default_factory=list)
    visualizations: Dict[str, str] = Field(default_factory=dict)


# ==============================================================================
# Module 2: Cleaning Log Schema
# ==============================================================================


class ExpectedColumnSchema(BaseModel):
    name: str
    semantic_type: str
    expected_dtype: str
    pii: bool = False
    nullable: bool = True
    expected_format: Optional[str] = None
    expected_range: Optional[Dict[str, float]] = None
    allowed_values: Optional[List[str]] = None


class QualityScoreBreakdown(BaseModel):
    completeness: float
    uniqueness: float
    validity: float
    consistency: float
    overall_score: float


class CleaningStepLog(BaseModel):
    step: str
    column: Optional[str] = None
    action: str
    records_affected: int = 0
    details: Dict[str, Any] = Field(default_factory=dict)


class CleaningLog(BaseModel):
    report_version: str = "1.0.0"
    generated_at: str
    dataset_name: str
    input_rows: int
    output_rows: int
    input_columns: int
    output_columns: int
    inferred_schema: List[ExpectedColumnSchema] = Field(default_factory=list)
    imputation_benchmark: Dict[str, Any] = Field(default_factory=dict)
    selected_imputation_strategy: str
    duplicates_removed: Dict[str, int] = Field(default_factory=dict)
    features_extracted: List[str] = Field(default_factory=list)
    quality_before: QualityScoreBreakdown
    quality_after: QualityScoreBreakdown
    quality_delta: float
    steps: List[CleaningStepLog] = Field(default_factory=list)
    artifacts: Dict[str, str] = Field(default_factory=dict)


# ==============================================================================
# Module 3: Validation Report Schema
# ==============================================================================


class RuleViolation(BaseModel):
    rule_name: str
    column: Optional[str] = None
    severity: str
    violation_count: int
    violation_pct: float
    sample_indices: List[int] = Field(default_factory=list)
    message: str


class NLPColumnClassification(BaseModel):
    column: str
    header_predicted_type: str
    value_inferred_type: str
    confidence: float
    is_mislabeled: bool
    semantic_inconsistency_count: int = 0
    details: str = ""


class AnomalyModelSummary(BaseModel):
    model_name: str
    flagged_count: int
    flagged_pct: float
    threshold: Optional[float] = None
    top_anomaly_indices: List[int] = Field(default_factory=list)


class DriftResult(BaseModel):
    column: str
    psi: Optional[float] = None
    ks_statistic: Optional[float] = None
    ks_pvalue: Optional[float] = None
    drift_detected: bool
    severity: str


class ModelEvaluationMetrics(BaseModel):
    model_name: str
    precision: float
    recall: float
    f1_score: float
    roc_auc: Optional[float] = None
    confusion_matrix: List[List[int]] = Field(default_factory=list)


class ValidationReport(BaseModel):
    report_version: str = "1.0.0"
    generated_at: str
    dataset_name: str
    rows_evaluated: int
    columns_evaluated: int
    gatekeeper_status: str  # PASS, WARN, FAIL
    overall_health_score: float
    error_severity_score: float
    anomaly_severity_score: float
    severity_counts: Dict[str, int] = Field(default_factory=dict)
    rule_violations: List[RuleViolation] = Field(default_factory=list)
    nlp_classifications: List[NLPColumnClassification] = Field(default_factory=list)
    anomaly_detection: List[AnomalyModelSummary] = Field(default_factory=list)
    consensus_anomaly_indices: List[int] = Field(default_factory=list)
    impossible_values_detected: List[Dict[str, Any]] = Field(default_factory=list)
    suspicious_patterns: List[Dict[str, Any]] = Field(default_factory=list)
    data_drift: List[DriftResult] = Field(default_factory=list)
    evaluation_metrics: List[ModelEvaluationMetrics] = Field(default_factory=list)
    visualizations: Dict[str, str] = Field(default_factory=dict)


def export_json_schemas(output_dir: str | Path) -> Dict[str, Path]:
    """Export JSON Schemas for all three module reports."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    mapping = {
        "profiling_report": ProfilingReport.model_json_schema(),
        "cleaning_log": CleaningLog.model_json_schema(),
        "validation_report": ValidationReport.model_json_schema(),
    }
    paths: Dict[str, Path] = {}
    for name, schema in mapping.items():
        path = out / f"{name}.schema.json"
        path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
        paths[name] = path
    return paths
