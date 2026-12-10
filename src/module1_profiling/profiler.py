"""Public Profiling API for Module 1 -> profiling_report.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from src.common.config import PipelineConfig, ProfilingConfig, load_config
from src.common.logging_utils import get_logger
from src.common.schemas import ProfilingReport
from src.module1_profiling.profiling_engine import (
    compute_correlation_matrix,
    compute_missing_matrix_summary,
    profile_columns,
)
from src.module1_profiling.rule_engine import evaluate_profiling_rules
from src.module1_profiling.visualizer import generate_profiling_visualizations

logger = get_logger("module1.profiler")


class DataProfiler:
    """Profiles any tabular dataset and produces profiling_report.json + charts."""

    def __init__(self, config: Optional[ProfilingConfig] = None):
        self.config = config or load_config().profiling

    def profile(
        self,
        data: Union[pd.DataFrame, str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        dataset_name: Optional[str] = None,
        generate_plots: bool = True,
    ) -> ProfilingReport:
        if isinstance(data, (str, Path)):
            path = Path(data)
            df = pd.read_csv(path)
            name = dataset_name or path.stem
        else:
            df = data.copy()
            name = dataset_name or "dataset"

        logger.info("Profiling dataset '%s' with shape (%d, %d).", name, df.shape[0], df.shape[1])

        column_profiles = profile_columns(df, self.config)
        missing_summary = compute_missing_matrix_summary(df)
        correlation_matrix = compute_correlation_matrix(df, method=self.config.correlation_method)
        alerts, suspicious_columns = evaluate_profiling_rules(df, column_profiles, self.config)

        pii_columns = [c.name for c in column_profiles if c.pii]
        total_cells = max(df.shape[0] * df.shape[1], 1)
        missing_cells = int(df.isna().sum().sum()) if not df.empty else 0

        visualizations = {}
        if generate_plots and output_dir is not None and not df.empty:
            plots_dir = Path(output_dir) / "plots" / "profiling"
            visualizations = generate_profiling_visualizations(df, plots_dir)
            logger.info("Generated %d profiling visualization(s).", len(visualizations))

        report = ProfilingReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            dataset_name=name,
            rows=int(df.shape[0]),
            columns=int(df.shape[1]),
            duplicate_rows=int(df.duplicated().sum()) if not df.empty else 0,
            missing_cells=missing_cells,
            missing_pct_total=round((missing_cells / total_cells) * 100.0, 3),
            missing_matrix_summary=missing_summary,
            correlation_matrix=correlation_matrix,
            pii_columns=pii_columns,
            suspicious_columns=suspicious_columns,
            column_profiles=column_profiles,
            alerts=alerts,
            visualizations=visualizations,
        )

        if output_dir is not None:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            report_file = out_path / "profiling_report.json"
            report_file.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
            logger.info("Saved profiling report to %s", report_file)

        return report


def profile_dataset(
    data: Union[pd.DataFrame, str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    config: Optional[PipelineConfig] = None,
    dataset_name: Optional[str] = None,
    generate_plots: bool = True,
) -> ProfilingReport:
    """Convenience function to profile a dataset and return ProfilingReport."""
    cfg = (config or load_config()).profiling
    return DataProfiler(cfg).profile(
        data=data,
        output_dir=output_dir,
        dataset_name=dataset_name,
        generate_plots=generate_plots,
    )
