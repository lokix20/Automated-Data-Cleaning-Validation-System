"""End-to-end Pipeline Orchestrator: Module 1 (Profile) -> Module 2 (Clean) -> Module 3 (Validate)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd

from src.common.config import PipelineConfig, load_config
from src.common.logging_utils import close_file_handlers, get_logger, setup_logging
from src.common.schemas import CleaningLog, ProfilingReport, ValidationReport, export_json_schemas
from src.module1_profiling.profiler import DataProfiler
from src.module2_cleaning.cleaner import DataCleaner
from src.module3_validation.validator import DataValidator


@dataclass
class PipelineResult:
    profiling_report: ProfilingReport
    cleaned_dataframe: pd.DataFrame
    cleaning_log: CleaningLog
    validation_report: ValidationReport
    output_dir: Path
    duration_seconds: float
    summary_path: Path


class PipelineOrchestrator:
    """Coordinates Profiling -> Cleaning -> Validation as a single automated data gatekeeper."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or load_config()

    def run(
        self,
        input_path: Union[str, Path],
        output_dir: Union[str, Path],
        reference_path: Optional[Union[str, Path]] = None,
        generate_plots: Optional[bool] = None,
        export_schemas: bool = False,
        log_level: Optional[str] = None,
    ) -> PipelineResult:
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input dataset not found: {in_path}")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        level = log_level or self.config.logging.level
        log_file = out_path / "logs" / self.config.logging.log_file
        setup_logging(level=level, log_file=log_file)
        logger = get_logger("module4.orchestrator")

        try:
            t0 = time.perf_counter()
            logger.info("=== Automated Data Cleaning & Validation Pipeline Started ===")
            logger.info("Input: %s | Output: %s", in_path, out_path)

            raw_df = pd.read_csv(in_path)
            dataset_name = in_path.stem
            do_plots = self.config.pipeline.generate_plots if generate_plots is None else generate_plots

            # Stage 1: Module 1 - Profiling
            logger.info("[Stage 1/3] Running Module 1: Advanced Data Profiling & Metadata Intelligence")
            profiler = DataProfiler(self.config.profiling)
            profiling_report = profiler.profile(
                raw_df,
                output_dir=out_path,
                dataset_name=dataset_name,
                generate_plots=do_plots,
            )

            # Stage 2: Module 2 - Cleaning & Transformation
            logger.info("[Stage 2/3] Running Module 2: Advanced Data Cleaning & Transformation Pipeline")
            cleaner = DataCleaner(self.config.cleaning, random_state=self.config.pipeline.random_state)
            cleaned_df, cleaning_log = cleaner.clean(
                raw_df,
                output_dir=out_path,
                profiling_report=profiling_report,
                dataset_name=dataset_name,
            )

            # Stage 3: Module 3 - AI Validation, Anomaly Detection & Rule Engine
            logger.info("[Stage 3/3] Running Module 3: AI Validation, Anomaly Detection & Rule Engine")
            ref_df = pd.read_csv(reference_path) if reference_path is not None else raw_df
            validator = DataValidator(self.config)
            validation_report = validator.validate(
                cleaned_df,
                output_dir=out_path,
                schemas=cleaning_log.inferred_schema,
                reference_data=ref_df,
                dataset_name=dataset_name,
                generate_plots=do_plots,
            )

            if export_schemas:
                schema_dir = out_path / "schemas"
                export_json_schemas(schema_dir)
                logger.info("Exported report JSON schemas to %s", schema_dir)

            duration = round(time.perf_counter() - t0, 3)
            summary: Dict[str, Any] = {
                "pipeline_name": self.config.pipeline.name,
                "pipeline_version": self.config.pipeline.version,
                "executed_at": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": duration,
                "input_file": str(in_path),
                "output_dir": str(out_path),
                "rows_in": profiling_report.rows,
                "rows_out": cleaning_log.output_rows,
                "columns_in": profiling_report.columns,
                "columns_out": cleaning_log.output_columns,
                "pii_columns": profiling_report.pii_columns,
                "imputation_strategy": cleaning_log.selected_imputation_strategy,
                "quality_before": cleaning_log.quality_before.overall_score,
                "quality_after": cleaning_log.quality_after.overall_score,
                "quality_delta": cleaning_log.quality_delta,
                "gatekeeper_status": validation_report.gatekeeper_status,
                "overall_health_score": validation_report.overall_health_score,
                "artifacts": {
                    "profiling_report": str(out_path / "profiling_report.json"),
                    "cleaned_data": str(out_path / "cleaned_data.csv"),
                    "cleaning_log": str(out_path / "cleaning_log.json"),
                    "validation_report": str(out_path / "validation_report.json"),
                    "log_file": str(log_file),
                },
            }
            summary_path = out_path / "pipeline_summary.json"
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

            if validation_report.gatekeeper_status == "FAIL":
                logger.error(
                    "Gatekeeper status: FAIL (health=%.2f). Review validation_report.json.",
                    validation_report.overall_health_score,
                )
            elif validation_report.gatekeeper_status == "WARN":
                logger.warning(
                    "Gatekeeper status: WARN (health=%.2f). Review warnings in validation_report.json.",
                    validation_report.overall_health_score,
                )
            else:
                logger.info(
                    "Gatekeeper status: PASS (health=%.2f, quality %.2f -> %.2f). Duration: %.2fs",
                    validation_report.overall_health_score,
                    cleaning_log.quality_before.overall_score,
                    cleaning_log.quality_after.overall_score,
                    duration,
                )

            return PipelineResult(
                profiling_report=profiling_report,
                cleaned_dataframe=cleaned_df,
                cleaning_log=cleaning_log,
                validation_report=validation_report,
                output_dir=out_path,
                duration_seconds=duration,
                summary_path=summary_path,
            )
        finally:
            close_file_handlers()


def run_pipeline(
    input_path: Union[str, Path],
    output_dir: Union[str, Path],
    config_path: Optional[Union[str, Path]] = None,
    reference_path: Optional[Union[str, Path]] = None,
    generate_plots: Optional[bool] = None,
    export_schemas: bool = False,
) -> PipelineResult:
    """Convenience function to execute the full end-to-end pipeline."""
    cfg = load_config(config_path)
    return PipelineOrchestrator(cfg).run(
        input_path=input_path,
        output_dir=output_dir,
        reference_path=reference_path,
        generate_plots=generate_plots,
        export_schemas=export_schemas,
    )
