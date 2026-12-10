"""Public Validation API for Module 3 -> validation_report.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

from src.common.config import PipelineConfig, load_config
from src.common.logging_utils import get_logger
from src.common.schemas import ExpectedColumnSchema, ValidationReport
from src.module2_cleaning.schema_inference import infer_expected_schema
from src.module3_validation.anomaly_detector import run_anomaly_detection
from src.module3_validation.error_drift import (
    detect_data_drift,
    detect_impossible_values,
    detect_suspicious_patterns,
)
from src.module3_validation.evaluator import evaluate_anomaly_models
from src.module3_validation.nlp_classifier import NLPColumnClassifier
from src.module3_validation.rule_validator import run_rule_validation

logger = get_logger("module3.validator")

SEVERITY_WEIGHTS = {"CRITICAL": 15.0, "HIGH": 6.0, "MEDIUM": 2.5, "LOW": 0.5}


class DataValidator:
    """AI Validation, Anomaly Detection & Rule Engine producing validation_report.json."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or load_config()
        self.nlp_classifier = NLPColumnClassifier(
            mislabeled_confidence=self.config.validation.nlp_mislabeled_confidence
        )

    def validate(
        self,
        data: Union[pd.DataFrame, str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        schemas: Optional[List[ExpectedColumnSchema]] = None,
        reference_data: Optional[Union[pd.DataFrame, str, Path]] = None,
        dataset_name: Optional[str] = None,
        generate_plots: Optional[bool] = None,
    ) -> ValidationReport:
        if isinstance(data, (str, Path)):
            path = Path(data)
            df = pd.read_csv(path)
            name = dataset_name or path.stem
        else:
            df = data.copy()
            name = dataset_name or "dataset"

        ref_df: Optional[pd.DataFrame] = None
        if reference_data is not None:
            ref_df = pd.read_csv(reference_data) if isinstance(reference_data, (str, Path)) else reference_data.copy()

        do_plots = self.config.pipeline.generate_plots if generate_plots is None else generate_plots
        out_path = Path(output_dir) if output_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        logger.info("Running Module 3 AI validation on '%s' (%d rows, %d cols).", name, df.shape[0], df.shape[1])

        active_schemas = schemas or infer_expected_schema(df, self.config.cleaning)

        # 1. Rule-based validation
        rule_violations = run_rule_validation(df, active_schemas)

        # 2. NLP column classification & mislabeled detection
        nlp_results = self.nlp_classifier.analyze_dataframe(df)

        # 3. AI anomaly detection (IF + LOF + PyTorch Autoencoder)
        anomaly_summaries, consensus_indices, raw_anom = run_anomaly_detection(
            df, self.config.validation, random_state=self.config.pipeline.random_state
        )

        # 4. AI-based error & drift detection
        impossible_vals = detect_impossible_values(df, active_schemas)
        suspicious_pats = detect_suspicious_patterns(df, active_schemas)
        drift_results = detect_data_drift(df, ref_df, self.config.validation)

        # 5. Model evaluation (Precision/Recall/Confusion Matrix/ROC curves)
        eval_metrics, viz = evaluate_anomaly_models(
            raw_anom["X"],
            self.config.validation,
            output_dir=out_path,
            generate_plots=do_plots,
            random_state=self.config.pipeline.random_state,
        )

        # 6. Validation Scoring & Gatekeeper Status
        severity_counts: Dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
        error_penalty = 0.0
        for v in rule_violations:
            severity_counts[v.severity] = severity_counts.get(v.severity, 0) + 1
            # Scale penalty by violation percentage + base severity
            error_penalty += SEVERITY_WEIGHTS.get(v.severity, 1.0) * min(2.0, 0.4 + v.violation_pct / 10.0)

        mislabeled_cnt = sum(1 for n in nlp_results if n.is_mislabeled)
        error_penalty += mislabeled_cnt * 8.0
        error_penalty += len(impossible_vals) * 6.0
        error_penalty += sum(1 for d in drift_results if d.severity == "HIGH") * 5.0

        error_severity_score = round(max(0.0, 100.0 - error_penalty), 2)

        n_rows = max(len(df), 1)
        consensus_rate = len(consensus_indices) / n_rows
        # Typical expected contamination ~3-5%; penalize strongly only when consensus anomalies exceed contamination
        excess_anom = max(0.0, consensus_rate - 0.03)
        anomaly_severity_score = round(max(0.0, 100.0 - (consensus_rate * 120.0 + excess_anom * 250.0)), 2)

        overall_health_score = round(0.65 * error_severity_score + 0.35 * anomaly_severity_score, 2)

        has_severe_critical = any(
            v.severity == "CRITICAL" and v.violation_pct >= 10.0 for v in rule_violations
        )

        if (
            overall_health_score >= self.config.pipeline.gatekeeper_pass_threshold
            and severity_counts["CRITICAL"] == 0
        ):
            status = "PASS"
        elif overall_health_score >= self.config.pipeline.gatekeeper_warn_threshold and not has_severe_critical:
            status = "WARN"
        else:
            status = "FAIL"

        report = ValidationReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            dataset_name=name,
            rows_evaluated=int(df.shape[0]),
            columns_evaluated=int(df.shape[1]),
            gatekeeper_status=status,
            overall_health_score=overall_health_score,
            error_severity_score=error_severity_score,
            anomaly_severity_score=anomaly_severity_score,
            severity_counts=severity_counts,
            rule_violations=rule_violations,
            nlp_classifications=nlp_results,
            anomaly_detection=anomaly_summaries,
            consensus_anomaly_indices=consensus_indices[:50],
            impossible_values_detected=impossible_vals,
            suspicious_patterns=suspicious_pats,
            data_drift=drift_results,
            evaluation_metrics=eval_metrics,
            visualizations=viz,
        )

        if out_path is not None:
            report_file = out_path / "validation_report.json"
            report_file.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
            logger.info(
                "Validation completed: status=%s, health_score=%.2f. Saved to %s",
                status,
                overall_health_score,
                report_file,
            )

        return report


def validate_dataset(
    data: Union[pd.DataFrame, str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[PipelineConfig] = None,
    schemas: Optional[List[ExpectedColumnSchema]] = None,
    reference_data: Optional[Union[pd.DataFrame, str, Path]] = None,
    dataset_name: Optional[str] = None,
    generate_plots: Optional[bool] = None,
) -> ValidationReport:
    """Convenience function to validate a dataset and return ValidationReport."""
    return DataValidator(config=config).validate(
        data=data,
        output_dir=output_dir,
        schemas=schemas,
        reference_data=reference_data,
        dataset_name=dataset_name,
        generate_plots=generate_plots,
    )
